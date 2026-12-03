#!/usr/bin/env python3
"""CPU-only proper-score supplement after immutable producer registries finish.

Public-model contrasts and both parent-weight arms are fixed in the separately
sealed plan. Availability depends on completion and coverage, never a metric.
Original scoring and rendering sources are never edited. NLL/Brier/RPS measure
probability fidelity; expected-value MAE is a point-summary error, not a proper
distributional rule. Bootstrap intervals are pointwise, with no multiple-testing
correction and no automatic winner or significance labels.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import fcntl
import json
from pathlib import Path
import time

import proper_score_comparison as kernel
from append_external_report import append_report
from metrics import atomic_json,digest,require

ROOT=Path(__file__).resolve().parents[2]
BASE=Path('/data3/lyq/usersim_baselines_20261022')
SCHEMA='usersim_public_probability_fidelity_supplement_v1'
PLAN_SCHEMA='usersim_public_proper_score_supplement_plan_v1'
INPUT_SHA='4dcacb91def4b355bf01a98a1d40712bc3646aa89877cb45f5c803ceaddb6580'
SOURCES=('scripts/baselines/finalize_proper_score_external.py','scripts/baselines/proper_score_comparison.py',
 'scripts/baselines/metrics.py','scripts/baselines/compare_baselines.py',
 'scripts/baselines/append_external_report.py','scripts/baselines/prepare_benchmark.py',
 'scripts/append_mixed_experiment_report.py')
ANCHOR='usersim-public-probability-fidelity-20261022'


def read(path):return json.loads(Path(path).read_text())
def now():return datetime.now(timezone.utc).isoformat()
def source_identity():return {str(ROOT/p):digest(ROOT/p) for p in SOURCES}
def stable_json(path,payload):
    path=Path(path)
    if path.exists():require(read(path)==payload,'Refusing changed sealed supplement artifact: '+str(path))
    else:atomic_json(path,payload)


def prepare(base=BASE,out=None):
    base=Path(base).resolve();out=Path(out or base/'runs/proper_score_external').resolve()
    require(out.is_relative_to(base),'Supplement outputs must reside on data3')
    plan=read(out/'plan.json');seal=read(out/'PREDECLARED.json')
    require(plan['schema']==PLAN_SCHEMA and seal['status']=='PASS' and seal['plan_sha256']==digest(out/'plan.json'),
            'Probability supplement plan is not the original sealed declaration')
    for p,want in plan['source_sha256'].items():require(digest(p)==want,'Preregistered probability kernel/dependency changed')
    require(plan['metrics']['seed']==20261022 and plan['CPU_kernel']['source_sha256']==digest(kernel.__file__),
            'Probability recipe differs from fixed seed/kernel')
    cfg={'schema':SCHEMA+'_runtime','base':str(base),'out':str(out),'plan_sha256':digest(out/'plan.json'),
        'predeclared_sha256':digest(out/'PREDECLARED.json'),'source_sha256':source_identity(),
        'contrasts':'All fixed available public models versusSFT; both fixed parent arms and UM-minus-parent weight contrasts.',
        'selection':'No test-score, confidence-interval or winner-based inclusion. No fitting/temperature tuning.',
        'append_anchor':ANCHOR,'resamples':1000,'seed':20261022,'cpu_only':True}
    stable_json(out/'runtime_request.json',cfg)
    stable_json(out/'RUNTIME_PREPARED.json',{'schema':SCHEMA+'_prepared','status':'PASS',
        'runtime_request_sha256':digest(out/'runtime_request.json'),'source_sha256':source_identity()})
    return cfg


def verify_runtime(out):
    out=Path(out).resolve();cfg=read(out/'runtime_request.json');seal=read(out/'RUNTIME_PREPARED.json')
    require(seal['status']=='PASS' and seal['runtime_request_sha256']==digest(out/'runtime_request.json')
            and cfg['source_sha256']==seal['source_sha256']==source_identity(),'Probability runtime/source changed')
    require(cfg['plan_sha256']==digest(out/'plan.json') and cfg['predeclared_sha256']==digest(out/'PREDECLARED.json'),
            'Changed original scientific declaration')
    return cfg,read(out/'plan.json')


def verify_producer(directory,allowed_status,*,schema):
    """Read only completion metadata and its immutable payload chain."""
    directory=Path(directory);path=directory/'COMPLETE.json'
    if not path.exists():return None
    seal=read(path)
    require(seal.get('schema')==schema and seal.get('status') in allowed_status,'Unexpected producer completion status/schema')
    require('registry.json' in seal['files_sha256'],'Producer does not bind its accepted model registry')
    evidence={str(path.resolve()):digest(path)}
    for name,want in seal['files_sha256'].items():
        p=(directory/name).resolve();require(p.is_relative_to(directory.resolve()) and digest(p)==want,'Changed producer payload: '+name)
        evidence[str(p)]=want
    for name,want in seal.get('evidence_sha256',{}).items():
        p=Path(name).resolve();require(digest(p)==want,'Changed producer evidence: '+name);evidence[str(p)]=want
    registry=read(directory/'registry.json')
    require(registry['schema']=='baseline_comparison_registry_v1','Unknown accepted producer registry')
    return {'seal':seal,'registry':registry,'evidence_sha256':evidence}


def terminal_failure(path):
    path=Path(path)
    if not path.exists():return None
    marker=read(path)
    if str(marker.get('status','')).upper()=='FAIL':
        return {'reason':'explicit_terminal_producer_failure','path':str(path),'sha256':digest(path),'producer':marker}
    return None


def snapshot_sources(base):
    base=Path(base);primary=verify_producer(base/'runs/finalization',('PASS','PARTIAL'),schema='usersim_baseline_finalization_v1')
    parent=verify_producer(base/'runs/parent_supplement',('PASS',),schema='usermirrorer_parent_weight_supplement_v1')
    blocked={}
    if primary is None:
        error=base/'runs/finalization/ERROR.json'
        # An explicit finalizer error after all producers have terminal seals is
        # a terminal dependency failure, not an endless ready-file wait.
        terms=[base/f'runs/campaign/{k}_execution/COMPLETE.json' for k in ('response','response_audit','usermirrorer','generic_simulators')]
        if all(p.exists() for p in terms):
            failure=terminal_failure(error)
            if failure:blocked['primary']=failure
    if parent is None:
        failure=terminal_failure(base/'runs/parent_supplement/execution/COMPLETE.json')
        if failure:blocked['parent_weight_contrast']=failure
        elif primary is not None:
            keys={e['key'] for e in primary['registry']['entries']}
            missing={'usermirrorer_direct','usermirrorer_reasoning'}-keys
            if missing:blocked['parent_weight_contrast']={'reason':'parent matched report cannotcomplete: fixedUMarm unavailable in sealedprimaryregistry',
                'missing_keys':sorted(missing),'primary_complete_sha256':primary['evidence_sha256'][str((base/'runs/finalization/COMPLETE.json').resolve())]}
    if 'primary' in blocked:
        blocked.setdefault('parent_weight_contrast',{'reason':'fixedSFTprimaryregistry unavailable becauseprimaryfinalizer failed',
            'primary_failure':blocked['primary']})
    return primary,parent,blocked


def derive_registry(plan,branch,primary,parent):
    """Only metadata/reference links change; original inputs/predictions stay fixed."""
    pindex={e['key']:e for e in primary['registry']['entries']}
    reference=pindex.get('sft4375')
    require(reference is not None,'Fixed SFT reference unavailable; cannot produce paired contrasts')
    require(reference['scope']=='ood7','SFT reference is not the declared seven-domain cohort')
    refs={};availability={};entries=[{**reference,'reference_key':None}]
    if branch=='primary':
        candidates=plan['primary']['fixed_model_keys'];source=pindex
        contrasts=[(key,'sft4375') for key in candidates]
    else:
        source={**pindex,**{e['key']:e for e in parent['registry']['entries']}}
        contrasts=[tuple(v) for v in plan['parent_weight_contrast']['fixed_contrasts']]
    for key,ref in contrasts:
        missing=[name for name in (key,ref) if name not in source]
        availability[key+' minus '+ref]={'available':not missing,'missing_keys':missing,
            'eligibility':'producer accepted completion/UID coverage; no score-based selection'}
        if missing:continue
        require(key not in refs or refs[key]==ref,'An arm has conflicting registered references in one branch')
        refs[key]=ref
        for name in (key,ref):
            if name not in {e['key'] for e in entries}:entries.append(dict(source[name]))
    for entry in entries:
        entry['reference_key']=refs.get(entry['key'])
        require(entry['scope']=='ood7' and Path(entry['input_path']).resolve()==Path(reference['input_path']).resolve()
                and Path(entry['label_path']).resolve()==Path(reference['label_path']).resolve(),
                'Probability comparison changed the fixed shared input or label cohort')
    return {'schema':'baseline_comparison_registry_v1','entries':entries,
            'scientific_plan_schema':plan['schema'],'branch':branch,'selection':'fixed before public results; completion-only availability'},availability


def fmt(value):return f'{value:.5f}'
def interval(stat):return f"{stat['delta_model_minus_reference']:+.5f} [{stat['ci95_percentile'][0]:+.5f}, {stat['ci95_percentile'][1]:+.5f}]"
def ordinal_unit(task):
    name=task.rsplit('/',1)[-1]
    if name=='rating':return 'rating points'
    if name in ('watch_ratio','watch_time'):return 'ordinal bin index'
    return 'declared option-value units'


def render_branch(data,availability,branch):
    lines=['# '+('Public simulators versus SFT4375' if branch=='primary' else 'Matched parent-weight probability contrasts'),'',
      'All registered available contrasts are shown. No model, epoch, prompt or variant is chosen from test scores.',
      '', 'NLL, Brier and RPS assess overall probability fidelity, combining calibration and resolution. Expected-value MAE is a point-summary error, not itself a proper distributional scoring rule.',
      '', 'Deltas are model minus reference; lower is better. Intervals are 1000 paired whole-user cluster bootstrap 95% percentile intervals. They are pointwise and have no multiple-comparison correction; this report does not automatically label winners or statistical significance.',
      '', 'The primary cohort contains the same31,695 fixed queries. Artificially balanced OOD calibration is conditional on that sampling distribution. UserMirrorer is known to have trained on MIND/KuaiRec, including one confirmed MIND event overlap; public pretraining exposure is not fully auditable. Historical project development has inspected these benchmarks.',
      '', '| Registered contrast | Availability | Reason |','|---|---|---|']
    for name,a in availability.items():lines.append(f"| {name} | {'eligible' if a['available'] else 'unavailable'} | {json.dumps(a.get('missing_keys',[]))} |")
    lines += ['', '| Contrast | Domain | N | NLL model/reference | ΔNLL [95%CI] | Brier model/reference | ΔBrier [95%CI] |',
              '|---|---|---:|---|---|---|---|']
    for name,groups in data['contrasts'].items():
        for group,metrics in groups.items():
            if not group.startswith('domain:'):continue
            a,b=metrics['nll'],metrics['brier']
            lines.append(f"| {name} | {group[7:]} | {a['n_questions']} | {fmt(a['model_mean'])}/{fmt(a['reference_mean'])} | {interval(a)} | {fmt(b['model_mean'])}/{fmt(b['reference_mean'])} | {interval(b)} |")
    lines += ['', '| Contrast | Task | N | ΔNLL [95%CI] | ΔBrier [95%CI] | ΔRPS [95%CI] | ΔExpected MAE [95%CI] | MAE unit |',
              '|---|---|---:|---|---|---|---|---|']
    for name,groups in data['contrasts'].items():
        for group,metrics in groups.items():
            if not group.startswith('task:'):continue
            task=group[5:];vals=[interval(metrics[k]) if k in metrics else 'NA' for k in ('nll','brier','rps','expected_mae')]
            lines.append('| '+' | '.join([name,task,str(metrics['nll']['n_questions']),*vals,ordinal_unit(task) if 'expected_mae' in metrics else 'NA'])+' |')
    lines += ['', 'Rating expectations use actual declared rating values. Watch-time and watch-ratio expectations use ordinal bin indices, not seconds or physical playback/duration ratios. RPS is dimensionless ordinal-CDF error; ordinal MAEs are never pooled across unrelated tasks.',
              '', 'NLL uses the original finite log probabilities, retaining correct loss when an exponentiated probability underflows to zero. Failed or missing rows are never filled with uniform scores.',
              '', 'These are single-step conditional predictions. They do not establish closed-loop causal simulation validity. Full statistics, source hashes and raw-score provenance remain in comparison.json.', '']
    return '\n'.join(lines)


def branch_result(base,out,plan,branch,primary,parent):
    directory=Path(out)/branch
    registry,availability=derive_registry(plan,branch,primary,parent)
    if (directory/'BRANCH_COMPLETE.json').exists():
        seal=read(directory/'BRANCH_COMPLETE.json')
        require(seal.get('schema')==SCHEMA+'_branch' and seal.get('branch')==branch
                and seal.get('status') in ('PASS','PARTIAL')
                and read(directory/'registry.json')==registry and read(directory/'availability.json')==availability,
                'Completed branch does not match the registered fixed contrasts')
        for p,want in seal['files_sha256'].items():require(digest(directory/p)==want,'Changed completed probability branch')
        for p,want in seal['producer_evidence_sha256'].items():require(digest(p)==want,'Changed completed producer evidence')
        kernel.run(directory/'registry.json',directory,resamples=1000,seed=20261022)
        return seal
    source=registry['entries'][0]['input_path'];require(digest(source)==INPUT_SHA,'Source is not the fixed31695 input bytes')
    directory.mkdir(parents=True,exist_ok=True)
    evidence=dict(primary['evidence_sha256'])
    if branch!='primary':evidence.update(parent['evidence_sha256'])
    registration={'schema':SCHEMA+'_branch_registration','branch':branch,'source_plan_sha256':digest(Path(out)/'plan.json'),
        'registry':registry,'availability':availability,'producer_evidence_sha256':evidence,'no_score_based_selection':True}
    stable_json(directory/'REGISTRY_PREPARED.json',registration)
    stable_json(directory/'registry.json',registry);stable_json(directory/'availability.json',availability)
    data=kernel.run(directory/'registry.json',directory,resamples=1000,seed=20261022)
    text=render_branch(data,availability,branch);report=directory/'report.md'
    if report.exists():require(report.read_text()==text,'Changed sealed branch report')
    else:report.write_text(text)
    status='PASS' if all(a['available'] for a in availability.values()) else 'PARTIAL'
    seal={'schema':SCHEMA+'_branch','status':status,'branch':branch,'no_test_selection':True,
        'files_sha256':{p:digest(directory/p) for p in ('REGISTRY_PREPARED.json','registry.json','availability.json','comparison.json','COMPLETE','report.md')},
        'producer_evidence_sha256':evidence}
    stable_json(directory/'BRANCH_COMPLETE.json',seal);return seal


def once(base=BASE,out=None,append=False):
    base=Path(base).resolve();out=Path(out or base/'runs/proper_score_external').resolve();cfg,plan=verify_runtime(out)
    if (out/'COMPLETE.json').exists():
        done=read(out/'COMPLETE.json')
        require(done['runtime_request_sha256']==digest(out/'runtime_request.json'),'Completed runtime identity differs')
        for p,want in done['files_sha256'].items():require(digest(out/p)==want,'Completed probability report changed')
        for p,want in done['evidence_sha256'].items():require(digest(p)==want,'Completed probability evidence changed')
        for branch,result in read(out/'branch_outcomes.json').items():
            if result['status'] in ('PASS','PARTIAL'):
                for p,want in result['files_sha256'].items():require(digest(out/branch/p)==want,'Completed nested probability payload changed')
        return done
    primary,parent,blocked=snapshot_sources(base);results={};waiting=[]
    for branch in ('primary','parent_weight_contrast'):
        if branch in blocked:results[branch]={'status':'BLOCKED','reason':blocked[branch]};continue
        if primary is None or (branch!='primary' and parent is None):waiting.append(branch);continue
        try:results[branch]=branch_result(base,out,plan,branch,primary,parent)
        except Exception as exc:
            atomic_json(out/(branch+'_ERROR.json'),{'status':'FAIL','type':type(exc).__name__,'error':str(exc),'at':now()})
            raise
    if waiting:
        atomic_json(out/'WAITING.json',{'schema':SCHEMA+'_waiting','status':'WAITING','at':now(),
            'waiting_for':waiting,'finished_branches':{k:v['status'] for k,v in results.items()}})
        return {'status':'WAITING','waiting_for':waiting}
    status='PASS' if all(v['status']=='PASS' for v in results.values()) else 'PARTIAL' if any(v['status'] in ('PASS','PARTIAL') for v in results.values()) else 'FAIL'
    text=['# Public user-simulator probability fidelity — fixed paired comparisons','',
          f'Supplement status: **{status}**. Availability is determined only by sealed producer completion and exact query coverage; no test result chooses a model or variant.','']
    evidence={str(out/'plan.json'):digest(out/'plan.json'),str(out/'runtime_request.json'):digest(out/'runtime_request.json')}
    for branch,result in results.items():
        text += ['## '+branch,'']
        if result['status']=='BLOCKED':
            reason=result['reason'];text += ['Unavailable: '+json.dumps(reason,ensure_ascii=False),'']
            if reason.get('path') and reason.get('sha256'):evidence[reason['path']]=reason['sha256']
            continue
        text += [(out/branch/'report.md').read_text()]
        evidence[str(out/branch/'BRANCH_COMPLETE.json')]=digest(out/branch/'BRANCH_COMPLETE.json')
        evidence.update(result['producer_evidence_sha256'])
    stable_json(out/'branch_outcomes.json',results);report=out/'report.md';body='\n'.join(text)
    if report.exists():require(report.read_text()==body,'Changed final probability supplement report')
    else:report.write_text(body)
    report_evidence={**evidence,str(report):digest(report),str(out/'branch_outcomes.json'):digest(out/'branch_outcomes.json')}
    if append:append_report(report,ANCHOR,'Public simulators: paired probability-fidelity contrasts',
        report_evidence,out/'append_transaction',root=ROOT,allowed_base=base)
    files=['plan.json','PREDECLARED.json','runtime_request.json','RUNTIME_PREPARED.json','branch_outcomes.json','report.md']
    if append:files.append('append_transaction/audit.json')
    done={'schema':SCHEMA,'status':status,'appended_to_exp_res':append,'runtime_request_sha256':digest(out/'runtime_request.json'),
        'files_sha256':{p:digest(out/p) for p in files},'evidence_sha256':report_evidence,'completed_at':now()}
    stable_json(out/'COMPLETE.json',done);return done


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','once','watch'))
    p.add_argument('--base',type=Path,default=BASE);p.add_argument('--out',type=Path);p.add_argument('--append',action='store_true')
    p.add_argument('--poll-seconds',type=float,default=30);a=p.parse_args(argv)
    require(0<a.poll_seconds<=60,'Polling must permit regular communication')
    out=Path(a.out or a.base/'runs/proper_score_external');out.mkdir(parents=True,exist_ok=True)
    with (out/'watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.mode=='prepare':prepare(a.base,out);print(json.dumps({'status':'PREPARED','out':str(out)}));return 0
        while True:
            try:result=once(a.base,out,a.append)
            except Exception as exc:
                atomic_json(out/'ERROR.json',{'status':'FAIL','type':type(exc).__name__,'error':str(exc),'at':now()});raise
            print(json.dumps({k:v for k,v in result.items() if k in ('status','waiting_for','completed_at')}),flush=True)
            if a.mode=='once' or result['status']!='WAITING':return 0 if result['status'] in ('PASS','PARTIAL','WAITING') else 1
            time.sleep(a.poll_seconds)

if __name__=='__main__':raise SystemExit(main())
