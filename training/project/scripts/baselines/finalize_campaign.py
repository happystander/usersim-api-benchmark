"""Read-only DAG finalization, fixed baseline registry, paired CIs and report append.

Prepare seals the model list and eligibility rules before waiting. Availability
depends only on completion, independent audit and exact coverage, never scores.
This process never launches inference/training or alters a producer controller.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
import compare_baselines as comparison
from prepare_benchmark import digest, jhash, require, rows, write_json
from append_external_report import append_report

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/data3/lyq/usersim_baselines_20261022')
SCHEMA = 'usersim_baseline_finalization_v1'
CONTROLLERS = ('response', 'response_audit', 'usermirrorer', 'generic_simulators')
RESPONSE_KEYS = tuple(f'{a}_{d}' for a in ('din','kuaisim_response') for d in ('kuaisar','movielens'))
OOD_KEYS = ('uniform','decider_v8_zero','sft4375','joint_rl4',
            'usermirrorer_direct','usermirrorer_reasoning','osim_direct','mimesis_reasoning')
EXCLUDED_UID = 'mind_large_dev_298825_N21018'
ANCHOR = 'usersim-baselines-20261022-final'


def now(): return datetime.now(timezone.utc).isoformat()
def read(path): return json.loads(Path(path).read_text())


def atomic(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.tmp.{os.getpid()}')
    with tmp.open('w') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def source_identity():
    files = [Path(__file__), Path(__file__).with_name('append_external_report.py'),
             Path(__file__).with_name('compare_baselines.py'), Path(__file__).with_name('metrics.py'),
             Path(__file__).with_name('prepare_benchmark.py'), ROOT/'scripts/append_mixed_experiment_report.py']
    return {str(p.resolve()):digest(p) for p in files}


def exposure(key):
    if key.startswith('usermirrorer'):
        return ('Public pretrained user simulator: published training includes MIND/KuaiRec. '
          'The inspected released 10k training subset has one exact MIND user-item-naive-timestamp '
          'event overlap (mind_large_dev_298825_N21018) among the fixed 4000 MIND queries. '
          'All 31695 primary queries are retained; a separately sealed MIND3999 diagnostic excludes '
          'only that known event. Neither the public subset audit nor that exclusion proves the '
          'full checkpoint/pretraining is leakage-free. Not a strictly unseen-domain result.')
    if key in ('sft4375','joint_rl4'):
        return ('Source-trained Decider; current fit uses no seven-domain test labels. Historical '
                'project evaluations may have informed method development; not a preregistered '
                'never-inspected development benchmark.')
    if key == 'decider_v8_zero': return 'Original un-RL Decider v8; no project adapter. Public checkpoint pretraining exposure cannot be fully audited.'
    if key == 'uniform': return 'No fitted parameters; equal option probabilities; deterministic first-option tie breaking.'
    if key.startswith(('din_','kuaisim_response_')):
        return ('Source-only train/validation fitting, validation-only checkpoint choice; fixed original '
                'source test is held out from this fit. This test may have been evaluated during '
                'historical Decider development and is not globally never inspected. KuaiSim-response '
                'is a response architecture adaptation, not a full interactive simulator reproduction.')
    return ('Public pretrained simulator checkpoint with conditional option-probability adapter. '
            'Generic prompt compatibility evaluation; not a complete reproduction of its original '
            'training/reward protocol. Public checkpoint pretraining overlap is not fully auditable.')


def declarations(base):
    base=Path(base).resolve(); data=base/'runs/data'; result=[]
    labels={'uniform':'Uniform', 'decider_v8_zero':'Decider v8 zero-shot', 'sft4375':'Decider SFT epoch1',
            'joint_rl4':'Decider joint RL epoch4','usermirrorer_direct':'UserMirrorer direct',
            'usermirrorer_reasoning':'UserMirrorer Thought→Behavior','osim_direct':'OSim direct compatibility',
            'mimesis_reasoning':'Mimesis reasoning compatibility'}
    for key in OOD_KEYS:
        if key=='uniform':
            folder=base/'runs/history_priors_v2'; preds=[folder/'uniform.predictions.jsonl']; seals=[folder/'COMPLETE']; controller=None; stages=[]
        elif key in ('decider_v8_zero','sft4375','joint_rl4'):
            folder=base/'runs/reference_models'/key; preds=[folder/'predictions.jsonl']; seals=[folder/'COMPLETE']; controller=None; stages=[]
        else:
            folder=base/'runs/llm'/key; preds=[folder/f'shard{i}/predictions.jsonl' for i in range(4)]
            seals=[p.with_name(p.name+'.COMPLETE.json') for p in preds]
            controller='usermirrorer' if key.startswith('usermirrorer') else 'generic_simulators'
            stages=[f'{key}_{i}' for i in range(4)]+['score_'+key]
            if controller=='generic_simulators': stages.insert(0,'compatibility_'+key)
        result.append({'key':key,'label':labels[key],'scope':'ood7',
            'input_path':str(data/'test/inputs.jsonl'),'label_path':str(data/'test/labels.jsonl'),
            'metrics_path':str(folder/('uniform.metrics.json' if key=='uniform' else 'metrics.json')),
            'prediction_paths':list(map(str,preds)),'seal_paths':list(map(str,seals)),
            'reference_key':None if key=='sft4375' else 'sft4375','exposure':exposure(key),
            'controller':controller,'stages':stages})
    for key in RESPONSE_KEYS:
        domain=key.split('_')[-1]; folder=base/'runs/response'/key/'evaluation'
        result.append({'key':key,'label':key,'scope':'source_test',
            'input_path':str(data/f'source_test/{domain}/inputs.jsonl'),
            'label_path':str(data/f'source_test/{domain}/labels.jsonl'),
            'metrics_path':str(folder/'metrics.json'),'prediction_paths':[str(folder/'predictions.jsonl')],
            'seal_paths':[str(folder/'predictions.jsonl.COMPLETE.json'),str(folder/'independent_audit.json.COMPLETE.json')],
            'audit_path':str(folder/'independent_audit.json'),
            'reference_key':f'din_{domain}' if key.startswith('kuaisim_response') else None,
            'exposure':exposure(key),'controller':'response',
            'stages':[f'{s}_{key}' for s in ('train','predict','score')]})
    return result


def prepare(base, out):
    base,out=Path(base).resolve(),Path(out).resolve()
    require(out.is_relative_to(base),'Finalization outputs must reside on the declared data volume')
    pins={}; campaign=base/'runs/campaign'
    for path in [base/'runs/data/manifest.json',base/'runs/data/COMPLETE',
                 base/'runs/data/test/READY.json',base/'runs/data/source_test/COMPLETE',
                 *(base/f'runs/data/source_test/{d}/READY.json' for d in ('kuaisar','movielens')),
                 base/'runs/audits/independent_isolation.json',base/'runs/audits/independent_isolation.COMPLETE',
                 campaign/'usermirrorer_exposure_audit/audit.json',
                 *(campaign/(c+'_plan.json') for c in CONTROLLERS),
                 *(campaign/(c+'_execution/campaign_config.json') for c in CONTROLLERS)]:
        require(path.is_file(),'Missing required predeclared evidence: '+str(path)); pins[str(path)]=digest(path)
    require(read(base/'runs/audits/independent_isolation.json')['status']=='PASS','Isolation audit failed')
    audit=read(campaign/'usermirrorer_exposure_audit/audit.json')
    require(audit['results']['MIND']['identical_tuple_row_uids']==[EXCLUDED_UID],
            'Exposure diagnostic differs from explicitly registered one-event exclusion')
    plan={'schema':SCHEMA+'_plan','base':str(base),'entries':declarations(base),
        'controllers':{c:{'directory':str(campaign/(c+'_execution')),'plan_path':str(campaign/(c+'_plan.json')),
                          'plan_sha256':pins[str(campaign/(c+'_plan.json'))],
                          'controller_source_sha256':read(campaign/(c+'_execution/campaign_config.json'))['controller_source_sha256']}
                       for c in CONTROLLERS},
        'eligibility':['all required producer stages PASS', 'sealed normalized probabilities on every fixed UID',
            'no missing/duplicate/extra UID and no failed-row imputation','source response independent audit actually PASS',
            'no model/epoch selection from test scores'],
        'failed_producer_audit_policy':'Only sealed terminal response producer failure can block a still-pending audit; successful producer requires real audit PASS',
        'diagnostic':{'name':'exclude_known_event_overlap','domain':'mind','excluded_uids':[EXCLUDED_UID],
            'keys':['decider_v8_zero','sft4375','joint_rl4','usermirrorer_direct','usermirrorer_reasoning'],
            'expected_rows':3999,
            'primary_test_unchanged':True,'claim':'3999 rows remove one known event, not proof of complete cleanliness'},
        'resamples':1000,'seed':20261022,'anchor':ANCHOR,'evidence_sha256':pins,
        'source_sha256':source_identity(),'prepared_at':now()}
    out.mkdir(parents=True,exist_ok=True); pp=out/'plan.json'
    if pp.exists():
        previous=read(pp); plan['prepared_at']=previous['prepared_at']; require(previous==plan,'Changed finalization plan/source')
        require(read(out/'PREPARED.json')['plan_sha256']==digest(pp),'Changed prepared plan'); return previous
    atomic(pp,plan); atomic(out/'PREPARED.json',{'schema':SCHEMA+'_prepared','status':'PASS','plan_sha256':digest(pp)})
    return plan


def verify_plan(out):
    out=Path(out); p=read(out/'plan.json')
    require(read(out/'PREPARED.json')['plan_sha256']==digest(out/'plan.json'),'Changed preregistration')
    require(p['source_sha256']==source_identity(),'Finalizer or frozen dependency changed')
    for path,sha in p['evidence_sha256'].items():require(Path(path).is_file() and digest(path)==sha,'Changed prerequisite: '+path)
    return p


def snapshot_controller(spec):
    directory=Path(spec['directory']); status_path=directory/'status.json'; marker=directory/'COMPLETE.json'
    if not status_path.exists():return {'terminal':False,'status':'MISSING','stages':{}}
    # Complete is immutable; a live status can be replaced atomically while read.
    raw=status_path.read_bytes(); status=json.loads(raw)
    require(status.get('plan_sha256')==spec['plan_sha256'],'Controller plan identity changed')
    if 'controller_source_sha256' in spec:
        require(status.get('controller_source_sha256')==spec['controller_source_sha256'],
                'Controller runtime source identity changed')
    result={'terminal':False,'status':'RUNNING','state':status,'stages':status.get('stages',{}),
            'status_sha256':__import__('hashlib').sha256(raw).hexdigest()}
    if marker.exists():
        complete=read(marker)
        require(complete.get('plan_sha256')==spec['plan_sha256'],'Terminal controller plan identity changed')
        if 'controller_source_sha256' in spec:
            require(complete.get('controller_source_sha256')==spec['controller_source_sha256'],
                    'Terminal controller source identity changed')
        require(complete.get('status_sha256')==result['status_sha256'],'Controller COMPLETE does not seal current state')
        require(all(s.get('status') in ('PASS','FAIL') for s in result['stages'].values()),'Controller sealed nonterminal stages')
        require(complete.get('status') in ('PASS','FAIL'),'Unknown controller completion status')
        require((complete['status']=='PASS')==all(s['status']=='PASS' for s in result['stages'].values()),
                'Controller completion summary disagrees with stage outcomes')
        result.update(terminal=True,status=complete['status'],complete=complete,
            complete_path=str(marker),complete_sha256=digest(marker))
    return result


def controller_state(plan):
    snapshots={k:snapshot_controller(v) for k,v in plan['controllers'].items()}
    response=snapshots['response']; audit=snapshots['response_audit']; propagated={}
    if response['terminal']:
        for key in RESPONSE_KEYS:
            failures={s:response['stages'].get(s) for s in ('predict_'+key,'score_'+key)
                      if response['stages'].get(s,{}).get('status')=='FAIL'}
            if failures:
                propagated[key]={'status':'BLOCKED_BY_FAILED_PRODUCER','rootcause':failures,
                    'audit_state_original':audit['stages'].get('audit_'+key),
                    'upstream_complete_sha256':response['complete_sha256']}
    if not audit['terminal'] and propagated:
        remaining=[key for key in RESPONSE_KEYS if key not in propagated and
                   audit['stages'].get('audit_'+key,{}).get('status') not in ('PASS','FAIL')]
        if not remaining:
            audit.update(terminal=True,status='BLOCKED_BY_FAILED_PRODUCER',
                terminal_reason='Every audit is actually terminal or blocked by a sealed failed producer',
                propagated_failures=propagated)
    ready=all(s['terminal'] for s in snapshots.values())
    return {'ready':ready,'controllers':snapshots,'blocked_audits':propagated,
            'waiting_for':[k for k,s in snapshots.items() if not s['terminal']]}


def stage_failure(entry, state):
    controller=entry['controller']; key=entry['key']
    if controller is None:return None
    if controller=='response' and key in state['blocked_audits']:return state['blocked_audits'][key]
    statuses=state['controllers'][controller]['stages']
    failed={s:statuses.get(s) for s in entry['stages'] if statuses.get(s,{}).get('status')!='PASS'}
    if failed:return {'reason':'Required producer stage did not PASS','stages':failed}
    if controller=='response':
        audit=state['controllers']['response_audit']['stages'].get('audit_'+key)
        if not audit or audit.get('status')!='PASS':return {'reason':'Independent response audit did not PASS','audit_state':audit}
    return None


def validate_entry(entry, compact_cache, out):
    evidence={}; comparison.verify_seals(entry['seal_paths'],evidence)
    ip=Path(entry['input_path']); key=str(ip.resolve())
    if key not in compact_cache:compact_cache[key]=comparison.compact_inputs(ip,out/'eligibility_cohorts')
    _,inputs=compact_cache[key]
    paths=[Path(p).resolve() for p in entry['prediction_paths']]
    for p in paths:require(str(p) in evidence and digest(p)==evidence[str(p)],'Prediction not bound to completion: '+str(p))
    # Checks each row's normalization/status and exact UID set, without labels.
    comparison.load_predictions(paths,inputs)
    metric=read(entry['metrics_path']); require(metric.get('status')=='PASS','Producer score report did not PASS')
    if entry['controller']=='response':
        receipt=read(entry['audit_path']); require(receipt.get('status')=='PASS' and receipt.get('production_result_eligible') is True,
                                                 'Independent response receipt is not production PASS')
        require(receipt['prediction']['predictions_sha256']==digest(paths[0]),'Audit binds another prediction')
    return evidence


def registry_entry(e, available):
    fields=('key','label','scope','input_path','label_path','metrics_path','prediction_paths','seal_paths','reference_key','exposure')
    result={k:e[k] for k in fields}; ref=result.get('reference_key')
    if ref and ref not in available:result['reference_key']=None;result['reference_unavailable']=ref
    return result


def fixed_exclusion_diagnostic(entries, plan, out):
    """Inputs/prediction subset is sealed before any sidecar labels are opened."""
    destination=out/'exclude_known_event_overlap'; destination.mkdir(exist_ok=True)
    reg_path=destination/'registry.json'
    if reg_path.exists():return comparison.run(reg_path,destination/'comparison',resamples=plan['resamples'],seed=plan['seed'])
    d=plan['diagnostic']; chosen=[e for e in entries if e['key'] in d['keys']]
    if not chosen:return None
    selected={}; ip=destination/'inputs.jsonl'; fields=('row_uid','id','domain','dataset','task','user_id','options','option_values','ordered')
    excluded=set(d['excluded_uids']); observed=set()
    with ip.open('w') as f:
        for r in rows(chosen[0]['input_path']):
            if r['row_uid'] in excluded:observed.add(r['row_uid']);continue
            if r['domain']!=d['domain']:continue
            small={k:r[k] for k in fields if k in r};selected[r['row_uid']]=small
            f.write(json.dumps(small,ensure_ascii=False)+'\n')
    require(observed==excluded,'Known event exclusion absent from primary cohort')
    require(len(selected)==d['expected_rows'],'Fixed diagnostic cohort has an unexpected row count')
    pred_files={}; evidence={str(ip):digest(ip)}
    for e in chosen:
        target=destination/e['key'];target.mkdir(exist_ok=True); pp=target/'predictions.jsonl'; seen=set()
        with pp.open('w') as f:
            for path in e['prediction_paths']:
                evidence[str(Path(path).resolve())]=digest(path)
                for r in rows(path):
                    if r['row_uid'] not in selected:continue
                    require(r['row_uid'] not in seen,'Repeated diagnostic prediction');seen.add(r['row_uid'])
                    f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
        require(seen==set(selected),'Diagnostic model lacks fixed cohort coverage');pred_files[e['key']]=pp
        write_json(target/'PREDICTIONS_COMPLETE',{'status':'PASS','predictions_sha256':digest(pp),
            'diagnostic':d,'primary_predictions_sha256':{p:digest(p) for p in e['prediction_paths']},'labels_read':False})
    write_json(destination/'PREDICTIONS_COMPLETE',{'status':'PASS','diagnostic':d,'labels_read':False,
        'n_questions':len(selected),'files_sha256':{'inputs.jsonl':digest(ip),
        **{str(p.relative_to(destination)):digest(p) for p in pred_files.values()}}})
    lp=destination/'labels.jsonl';seen=set()
    with lp.open('w') as f:
        for r in rows(chosen[0]['label_path']):
            if r['row_uid'] in selected:
                require(r['row_uid'] not in seen,'Repeated diagnostic label');seen.add(r['row_uid'])
                f.write(json.dumps(r,ensure_ascii=False)+'\n')
    require(seen==set(selected),'Diagnostic sidecar lacks fixed cohort')
    source_files={str(Path(chosen[0][field]).resolve()):digest(chosen[0][field]) for field in ('input_path','label_path')}
    for e in chosen:
        source_files.update({str(Path(p).resolve()):digest(p) for p in e['prediction_paths']})
        source_files.update({str(Path(p).resolve()):digest(p) for p in e['seal_paths']})
    write_json(destination/'COHORT_COMPLETE.json',{'status':'PASS','diagnostic':d,'n_questions':len(selected),
        'files_sha256':{'inputs.jsonl':digest(ip),'labels.jsonl':digest(lp),
                       'PREDICTIONS_COMPLETE':digest(destination/'PREDICTIONS_COMPLETE'),**source_files},
        'primary_evidence_sha256':evidence})
    rr=[];available={e['key'] for e in chosen}
    for e in chosen:
        x=dict(e);x.update(input_path=str(ip),label_path=str(lp),prediction_paths=[str(pred_files[e['key']])],
            seal_paths=[str(destination/'COHORT_COMPLETE.json'),str(pred_files[e['key']].parent/'PREDICTIONS_COMPLETE')])
        x=registry_entry(x,available);rr.append(x)
    atomic(reg_path,{'schema':comparison.SCHEMA,'diagnostic':d,'entries':rr})
    return comparison.run(reg_path,destination/'comparison',resamples=plan['resamples'],seed=plan['seed'])


def report_text(status, availability, out, comparison_result, plan):
    n=sum(x['available'] for x in availability.values())
    lines=['# User simulator baseline campaign — final accounting','',f'Campaign status: **{status}**; {n}/{len(availability)} predeclared models eligible.',
       '', 'Eligibility was fixed before waiting and uses sealed completion, full UID coverage and independent source-model audits. No test score was used for model/checkpoint inclusion. Failed models are unavailable; no rows are silently dropped and no probabilities are imputed.',
       '', '| Predeclared model | Scope | Availability | Reason |','|---|---|---|---|']
    for e in plan['entries']:
        a=availability[e['key']];reason='All completion/coverage conditions passed' if a['available'] else json.dumps(a['reason'],ensure_ascii=False)
        lines.append(f"| {e['key']} | {e['scope']} | {'eligible' if a['available'] else 'unavailable'} | {reason.replace('|','/').replace(chr(10),' ')} |")
    lines+=['','The seven-domain primary cohort remains 31,695 queries. Balanced OOD probability calibration is conditional on that supplied sampling distribution. The source-domain test retains all 206,165 original valid questions. Historical project development may have inspected these tests.',
        '',exposure('usermirrorer_direct'),'',
        'The fixed MIND3999 diagnostic excludes one known public-training event for every compared model. It does not replace the full MIND4000 primary result and does not certify complete absence of overlap.','']
    if comparison_result:lines += [(out/'comparison/report.md').read_text()]
    diagnostic=out/'exclude_known_event_overlap/comparison/report.md'
    if diagnostic.exists():lines+=['','## Fixed known-event-overlap diagnostic','',diagnostic.read_text()]
    for title,path in [('History-prior six-domain comparison',Path(plan['base'])/'runs/comparison_history/report.md'),
                       ('Independent split isolation audit',Path(plan['base'])/'runs/audits/independent_isolation.json')]:
        if path.exists():lines+=['',f'[{title}]({path})']
    lines+=['','Full missing reasons and controller root causes: [availability.json](availability.json).',
            'All full per-task metrics, calibration statistics and bootstrap intervals are retained in comparison/comparison.json.','']
    return '\n'.join(lines)


def finalize(out, *, root=ROOT, append=True):
    out=Path(out).resolve();plan=verify_plan(out)
    if (out/'COMPLETE.json').exists():
        complete=read(out/'COMPLETE.json')
        require(complete['plan_sha256']==digest(out/'plan.json'),'Completed finalization uses another plan')
        for p,sha in complete['files_sha256'].items():require(digest(out/p)==sha,'Changed finalized output: '+p)
        for p,sha in complete['evidence_sha256'].items():require(digest(p)==sha,'Changed finalized evidence: '+p)
        return complete
    state=controller_state(plan)
    if not state['ready']:
        atomic(out/'WAITING.json',{'schema':SCHEMA+'_waiting','at':now(),'waiting_for':state['waiting_for'],
            'controller_status':{k:v['status'] for k,v in state['controllers'].items()},
            'blocked_audits':state['blocked_audits']})
        return {'status':'WAITING','waiting_for':state['waiting_for']}
    if (out/'availability.json').exists():
        frozen=read(out/'availability.json');availability=frozen['models'];entries=read(out/'registry.json')['entries']
        evidence=frozen['evidence_sha256']
        for p,sha in evidence.items():require(digest(p)==sha,'Changed finalized producer evidence: '+p)
    else:
        availability={};accepted=[];compact_cache={};evidence=dict(plan['evidence_sha256'])
        for c,s in state['controllers'].items():
            snapshot=out/'controller_snapshots'/f'{c}.json';atomic(snapshot,s)
            evidence[str(snapshot)]=digest(snapshot)
            if s.get('complete_path'):evidence[s['complete_path']]=s['complete_sha256']
        for e in plan['entries']:
            failure=stage_failure(e,state)
            if failure is None:
                try:evidence.update(validate_entry(e,compact_cache,out))
                except Exception as exc:failure={'reason':'Eligibility validation failed','type':type(exc).__name__,'message':str(exc)}
            availability[e['key']]={'available':failure is None,'reason':failure}
            if failure is None:accepted.append(e)
        available={e['key'] for e in accepted};entries=[registry_entry(e,available) for e in accepted]
        atomic(out/'registry.json',{'schema':comparison.SCHEMA,'predeclared_plan_sha256':digest(out/'plan.json'),
            'unavailable':{k:v['reason'] for k,v in availability.items() if not v['available']},'entries':entries})
        atomic(out/'availability.json',{'schema':SCHEMA+'_availability','models':availability,'evidence_sha256':evidence,
            'controller_status':{k:v['status'] for k,v in state['controllers'].items()},'at':now()})
    result=None
    if entries:result=comparison.run(out/'registry.json',out/'comparison',resamples=plan['resamples'],seed=plan['seed'])
    fixed_exclusion_diagnostic(entries,plan,out)
    all_pass=all(v['available'] for v in availability.values()) and all(v['status']=='PASS' for v in state['controllers'].values())
    status='PASS' if all_pass else 'PARTIAL' if entries else 'FAIL'
    report=out/'report.md'; text=report_text(status,availability,out,result,plan)
    if report.exists():require(report.read_text()==text,'Final report changed on resume')
    else:report.write_text(text)
    report_evidence={str(out/p):digest(out/p) for p in ('plan.json','PREPARED.json','availability.json','registry.json','report.md')}
    for p in (out/'comparison/COMPLETE',out/'exclude_known_event_overlap/comparison/COMPLETE'):
        if p.exists():report_evidence[str(p)]=digest(p)
    if append:
        append_report(report,plan['anchor'],'User simulator baselines: fixed OOD and source-domain tests',
            report_evidence,out/'append_transaction',root=root,allowed_base=plan['base'])
    files=['plan.json','PREPARED.json','availability.json','registry.json','report.md']
    if append:files.append('append_transaction/audit.json')
    complete={'schema':SCHEMA,'status':status,'eligible_models':len(entries),'predeclared_models':len(plan['entries']),
        'plan_sha256':digest(out/'plan.json'),'at':now(),'appended_to_exp_res':append,
        'files_sha256':{p:digest(out/p) for p in files},'evidence_sha256':{**evidence,**report_evidence}}
    atomic(out/'COMPLETE.json',complete);return complete


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('mode',choices=('prepare','once','watch'))
    ap.add_argument('--base',type=Path,default=BASE);ap.add_argument('--out',type=Path)
    ap.add_argument('--poll-seconds',type=float,default=30);a=ap.parse_args(argv)
    out=(a.out or a.base/'runs/finalization').resolve()
    if a.mode=='prepare':print(json.dumps({'status':'PREPARED','out':str(out),'models':len(prepare(a.base,out)['entries'])}));return
    require((out/'PREPARED.json').exists(),'Run prepare before once/watch')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'finalizer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:result=finalize(out)
            except Exception as exc:
                atomic(out/'ERROR.json',{'schema':SCHEMA+'_error','status':'FAIL','at':now(),
                    'type':type(exc).__name__,'message':str(exc),'not_all_models_successful':True})
                raise
            print(json.dumps({'at':now(),**{k:result[k] for k in ('status','eligible_models','predeclared_models','waiting_for') if k in result}}),flush=True)
            if result['status']!='WAITING' or a.mode=='once':return
            time.sleep(max(1,min(60,a.poll_seconds)))


if __name__=='__main__':main()
