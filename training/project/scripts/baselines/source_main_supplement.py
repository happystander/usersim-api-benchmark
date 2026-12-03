"""Fixed matched source-test supplement; never choose models using test scores.

Predeclare released v8/SFT4375/jointRL4 and four source response controls. Native
policies must finish every shard of the same30000-row cohort; controls retain
their independent audit and are copied to exactly the matching domain UIDs.
All copies are sealed before labels are read for unified metrics and CIs.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import time
import compare_baselines as compare
from append_external_report import append_report
from compile_native_source_test import BASE,ROOT,atomic,read,sha,jhash,require,now

SCHEMA='usersim_source_matched_supplement_v1'
NATIVE_KEYS=('decider_v8_zero','sft4375','joint_rl4')
CONTROL_KEYS=tuple(f'{a}_{d}' for a in ('din','kuaisim_response') for d in ('kuaisar','movielens'))
BASE_SHA='49ca58057fd0cc34a70ffdbf5b8353659868a551fdcf1d3c395693041db1d588'
ADAPTER_SHA={'decider_v8_zero':None,'sft4375':'74e66777775fc1b3c811a7564dc46b6481170b6c3075392576d78d5e473051be',
             'joint_rl4':'94cad9a662e6dd5225d3cde8d85d32f3e25a0bb4e28e464be6538681a9d59014'}


def source_identity():
    names=('source_main_supplement.py','compile_native_source_test.py','compare_baselines.py',
           'metrics.py','append_external_report.py','partition_source_test_main_cohort.py')
    return {str(Path(__file__).with_name(n).resolve()):sha(Path(__file__).with_name(n)) for n in names}


def model_declarations(base):
    result=[]
    for key in NATIVE_KEYS:
        folder=base/'runs/source_native'/key
        result.append({'key':key,'kind':'native','domains':['kuaisar','movielens'],
            'policy':'base' if key=='decider_v8_zero' else key,
            'expected_model':{'policy':'base' if key=='decider_v8_zero' else key,
                             'base_model_sha256':BASE_SHA,'adapter_sha256':ADAPTER_SHA[key]},
            'prediction_paths':[str(folder/f'shard{i}/predictions.jsonl') for i in range(4)],
            'seal_paths':[str(folder/f'shard{i}/COMPLETE') for i in range(4)],
            'required_rows':30000,'selection':'fixed released un-RL v8 / SFT epoch1step4375 / jointRL epoch4step10360; no test model selection'})
    for key in CONTROL_KEYS:
        folder=base/'runs/response'/key/'evaluation';domain=key.split('_')[-1]
        result.append({'key':key,'kind':'response','domains':[domain],
            'prediction_paths':[str(folder/'predictions.jsonl')],
            'seal_paths':[str(folder/'predictions.jsonl.COMPLETE.json'),str(folder/'independent_audit.json.COMPLETE.json')],
            'audit_path':str(folder/'independent_audit.json'),
            'required_rows':20000 if domain=='kuaisar' else 10000,
            'full_source_rows':196165 if domain=='kuaisar' else 10000,
            'selection':'source train fit; source validation-only checkpoint choice; independent audit required'})
    return result


def validate_native_plan(plan,base):
    """Verify the fixed production commands before any new test result exists."""
    expected={str((base/f'runs/source_native/{key}/shard{i}').resolve()):(key,i)
              for key in NATIVE_KEYS for i in range(4)};seen=set()
    for stage in plan['stages']:
        argv=stage['argv']
        if '--out' not in argv:continue
        destination=str(Path(argv[argv.index('--out')+1]).resolve())
        if destination not in expected:continue
        require(destination not in seen,'Duplicate fixed native production stage');seen.add(destination)
        key,index=expected[destination];policy='base' if key=='decider_v8_zero' else key
        require('--policy' in argv and argv[argv.index('--policy')+1]==policy,'Wrong predeclared native policy')
        require('--shard-index' in argv and int(argv[argv.index('--shard-index')+1])==index,'Native shard/output mismatch')
        require('--compiled' in argv and Path(argv[argv.index('--compiled')+1]).resolve()==base/'runs/native_source_test_main30000',
                'Native production must use the independent equal-shard matched30000 cache')
        require('--allow-smoke' not in argv and any(Path(x).name=='native_decider_adapter_v2.py' for x in argv),
                'Production stage uses a smoke allowance or another adapter')
    require(seen==set(expected),'Native production plan does not cover exactly3policies×4shards')


def prepare(base,out, *, native_plan=None,native_controller=None):
    base,out=Path(base).resolve(),Path(out).resolve();require(out.is_relative_to(base),'New supplement artifacts must reside on data3')
    native_plan=Path(native_plan or base/'runs/campaign/source_native_plan.json').resolve()
    native_controller=Path(native_controller or base/'runs/campaign/source_native_execution').resolve()
    data=base/'runs/data/source_test_main30000';evidence={}
    for p in [data/'selection_plan.json',data/'READY.json',data/'INPUTS_COMPLETE.json',data/'LABELS_READY.json',
              data/'DOMAIN_PARTITION_COMPLETE.json',*(data/d/'COMPLETE' for d in ('kuaisar','movielens')),
              base/'runs/audits/independent_isolation.json',native_plan,
              base/'runs/campaign/response_plan.json',base/'runs/campaign/response_audit_plan.json',
              base/'runs/native_source_test_main30000/READY.json',base/'runs/native_source_test_main30000/COMPLETE.json',
              Path(__file__).with_name('native_decider_adapter.py'),Path(__file__).with_name('native_decider_adapter_v2.py')]:
        require(p.is_file(),'Missing supplement preflight evidence: '+str(p));evidence[str(p)]=sha(p)
    require(read(data/'READY.json')['domains']=={'movielens':10000,'kuaisar':20000},'Matched cohort denominator changed')
    require(read(base/'runs/audits/independent_isolation.json')['status']=='PASS','Isolation audit did not PASS')
    validate_native_plan(read(native_plan),base)
    # Bind the pre-existing model-choice registries, not their test scores.
    for key in ('sft4375','joint_rl4'):
        ref=base/'runs/reference_models'/key/'run_config.json';evidence[str(ref)]=sha(ref)
        cfg=read(ref);paths=[Path(p) for p in cfg['sources'] if p.endswith('/rating/run_config.json')]
        require(len(paths)==1,'Ambiguous predeclared model source');p=paths[0]
        require(sha(p)==cfg['sources'][str(p)]['sha256'],'Historical model registry changed');evidence[str(p)]=sha(p)
    plan={'schema':SCHEMA+'_plan','base':str(base),'cohort_directory':str(data),
        'native_cache_directory':str(base/'runs/native_source_test_main30000'),'models':model_declarations(base),
        'controllers':{'native':{'directory':str(native_controller),'plan_path':str(native_plan),'plan_sha256':sha(native_plan)},
            **{c:{'directory':str(base/f'runs/campaign/{c}_execution'),
                  'plan_path':str(base/f'runs/campaign/{c}_plan.json'),'plan_sha256':sha(base/f'runs/campaign/{c}_plan.json')}
               for c in ('response','response_audit')}},
        'eligibility':'all native4shards and30000UIDs; response entire completed producer plus independent actual PASS audit; no probability imputation/subcohort deletion',
        'source_test_scope':'matched30000 questions: KuaiSAR2000per10task selected solely by fixed UIDhash, MovieLens10000all; natural within-task class rates',
        'full_source_control_scope':'separate retained full-source results: KuaiSAR196165, MovieLens10000; never mix those denominators with matched20k',
        'references':'SFT versus originalv8; RL4 versus SFT; both response controls versus RL4, per-domain exact sameUIDs. Missing reference -> NA, never pick another by score.',
        'resamples':1000,'seed':20261022,'anchor':'usersim-source-matched30000-20261022',
        'evidence_sha256':evidence,'source_sha256':source_identity(),'prepared_at':now()}
    out.mkdir(parents=True,exist_ok=True);pp=out/'plan.json'
    if pp.exists():
        previous=read(pp);plan['prepared_at']=previous['prepared_at'];require(plan==previous,'Changed source supplement plan');return previous
    atomic(pp,plan);atomic(out/'PREPARED.json',{'status':'PASS','plan_sha256':sha(pp),'predeclared_models':7});return plan


def verify_plan(out):
    p=read(out/'plan.json');require(read(out/'PREPARED.json')['plan_sha256']==sha(out/'plan.json'),'Supplement plan changed')
    require(p['source_sha256']==source_identity(),'Supplement runtime changed after preregistration')
    for path,s in p['evidence_sha256'].items():require(sha(path)==s,'Supplement prerequisite changed: '+path)
    return p


def snapshot(spec):
    directory=Path(spec['directory']);sp=directory/'status.json';cp=directory/'COMPLETE.json'
    if not sp.exists():return {'terminal':False,'status':'MISSING','stages':{}}
    s=read(sp);require(s['plan_sha256']==spec['plan_sha256'],'Producer controller plan changed')
    result={'terminal':False,'status':'RUNNING','state':s,'stages':s['stages']}
    if cp.exists():
        c=read(cp);require(c['plan_sha256']==spec['plan_sha256'] and c['status_sha256']==sha(sp),'Controller does not seal current status')
        require(c['status'] in ('PASS','FAIL') and all(x['status'] in ('PASS','FAIL') for x in s['stages'].values()),'Nonterminal controller seal')
        require((c['status']=='PASS')==all(x['status']=='PASS' for x in s['stages'].values()),'Controller terminal outcome inconsistent')
        result.update(terminal=True,status=c['status'],complete_path=str(cp),complete_sha256=sha(cp))
    return result


def readiness(plan):
    state={k:snapshot(v) for k,v in plan['controllers'].items()};blocked={}
    if state['response']['terminal']:
        for key in CONTROL_KEYS:
            failures={s:state['response']['stages'].get(s) for s in ('predict_'+key,'score_'+key)
                      if state['response']['stages'].get(s,{}).get('status')=='FAIL'}
            if failures:blocked[key]={'reason':'BLOCKED_BY_FAILED_PRODUCER','rootcause':failures,
                'audit_state_original':state['response_audit']['stages'].get('audit_'+key),
                'upstream_complete_sha256':state['response']['complete_sha256']}
    a=state['response_audit']
    if not a['terminal'] and blocked and all(k in blocked or a['stages'].get('audit_'+k,{}).get('status') in ('PASS','FAIL') for k in CONTROL_KEYS):
        a.update(terminal=True,status='BLOCKED_BY_FAILED_PRODUCER',propagated_failures=blocked)
    return {'ready':all(x['terminal'] for x in state.values()),'controllers':state,'blocked_audits':blocked}


def copy_model(model,plan,out,inputs_by_domain,selected):
    evidence={};compare.verify_seals(model['seal_paths'],evidence)
    for p in model['prediction_paths']:require(str(Path(p).resolve()) in evidence,'Unbound source prediction')
    if model['kind']=='response':
        a=read(model['audit_path']);require(a['status']=='PASS' and a.get('production_result_eligible') is True,'Response independent audit is not PASS')
        require(a['prediction']['predictions_sha256']==sha(model['prediction_paths'][0]),'Audit binds another prediction')
    else:
        for p in model['prediction_paths']:
            cfg=read(Path(p).parent/'run_config.json')
            require(cfg['model']==model['expected_model'] and cfg.get('production_result_eligible') is True,'Native model or cache identity differs')
            require(cfg['temperature']==1.0 and cfg['calibration']=='none' and cfg['constant_structural_gold']==0
                and cfg['test_labels_read'] is False,'Native inference violates fixed no-GT probability protocol')
    wanted={u for d in model['domains'] for u in inputs_by_domain[d]};seen=set();files={};handles={};prior_seals={}
    for domain in model['domains']:
        d=out/'derivatives'/model['key']/domain;d.mkdir(parents=True,exist_ok=True)
        if (d/'PREDICTIONS_COMPLETE').exists():
            old=read(d/'PREDICTIONS_COMPLETE');compare.verify_seals([str(d/'PREDICTIONS_COMPLETE')],evidence)
            require(old['model']==model['key'] and old['domain']==domain
                and old['selection_plan_sha256']==sha(Path(plan['cohort_directory'])/'selection_plan.json'),
                'Existing derivative belongs to another fixed model/cohort')
            prior_seals[domain]=old
        files[domain]=d/'predictions.jsonl'
        # Reconstruct into an owned temporary file; a sealed payload can never
        # be overwritten. This also recovers a crash between two domain seals.
        handles[domain]=(d/'predictions.jsonl.building').open('w')
    total_rows=0
    try:
        for p in model['prediction_paths']:
            for r in compare.rows(p):
                total_rows+=1;uid=r['row_uid']
                if uid not in wanted:
                    require(model['kind']=='response','Native completed model contains an extra primary-cohort UID');continue
                require(uid not in seen,'Duplicate model prediction UID');seen.add(uid);d=selected[uid]['domain']
                compare.validate_probability(r,len(inputs_by_domain[d][uid]['options']))
                require(r.get('input_row_sha256')==selected[uid]['input_row_sha256'],'Prediction visible input row differs from predeclared source row')
                if model['kind']=='native':
                    require(r['model']==model['expected_model'] and r['source_row_index']==selected[uid]['source_row_index'],'Native fixed policy/source-row mismatch')
                    require(r['context_audit']['native_input_ids_sha256']==selected[uid]['native_input_ids_sha256'],'Native token identity mismatch')
                handles[d].write(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    finally:
        for h in handles.values():h.close()
    require(seen==wanted and len(seen)==model['required_rows'],'Model missing fixed selected UID coverage')
    require(total_rows==(model['full_source_rows'] if model['kind']=='response' else model['required_rows']),
            'Original producer full-source coverage differs')
    result=[];source_files={str(Path(p).resolve()):sha(p) for p in [*model['prediction_paths'],*model['seal_paths']]}
    data=Path(plan['cohort_directory'])
    for domain,p in files.items():
        d=p.parent;seal=d/'PREDICTIONS_COMPLETE'
        building=d/'predictions.jsonl.building'
        if domain in prior_seals:
            require(sha(building)==sha(p),'Reconstructed derivative differs from already sealed probabilities');building.unlink()
        else:building.replace(p)
        new_seal={'schema':SCHEMA+'_derivative','status':'PASS','model':model['key'],'domain':domain,
            'n_questions':len(inputs_by_domain[domain]),'selection_plan_sha256':sha(data/'selection_plan.json'),
            'labels_read':False,'source_prediction_rows':total_rows,
            'files_sha256':{'predictions.jsonl':sha(p),**source_files}}
        if domain in prior_seals:require(prior_seals[domain]==new_seal,'Existing derivative seal differs')
        else:atomic(seal,new_seal)
        key=model['key'] if model['kind']=='response' else model['key']+'_'+domain
        ref=('joint_rl4_'+domain if model['kind']=='response' else
             'sft4375_'+domain if model['key']=='joint_rl4' else
             'decider_v8_zero_'+domain if model['key']=='sft4375' else None)
        result.append({'key':key,'label':model['key'],'scope':'source_test','input_path':str(data/domain/'inputs.jsonl'),
            'label_path':str(data/domain/'labels.jsonl'),'prediction_paths':[str(p)],'metrics_path':str(d/'metrics.json'),
            'seal_paths':[str(seal),str(data/domain/'COMPLETE')],'reference_key':ref,
            'exposure':'Fixed matched source test. Source-trained checkpoints and validation-only response selection; historical development may have inspected original test pools. Native T=1, no calibration; no test-guided tuning.'})
    return result,evidence


def run(out, *, root=ROOT,append=True):
    out=Path(out).resolve();p=verify_plan(out)
    if (out/'COMPLETE.json').exists():
        c=read(out/'COMPLETE.json')
        for n,s in c['files_sha256'].items():require(sha(out/n)==s,'Changed completed source supplement')
        for path,s in c['evidence_sha256'].items():require(sha(path)==s,'Changed source supplement evidence')
        return c
    state=readiness(p)
    if not state['ready']:
        pending=[k for k,v in state['controllers'].items() if not v['terminal']]
        atomic(out/'WAITING.json',{'status':'WAITING','controllers':pending,'at':now()});return {'status':'WAITING','controllers':pending}
    if (out/'availability.json').exists():
        availability=read(out/'availability.json');entries=read(out/'registry.json')['entries'];evidence=availability['evidence_sha256']
        for path,s in evidence.items():require(sha(path)==s,'Changed sealed supplement producer')
    else:
        data=Path(p['cohort_directory']);inputs_by_domain={}
        for domain in ('kuaisar','movielens'):
            _,inputs_by_domain[domain]=compare.compact_inputs(data/domain/'inputs.jsonl',out/'cohorts')
        selected={r['row_uid']:r for r in compare.rows(data/'selected_uids.jsonl')}
        entries=[];models={};evidence=dict(p['evidence_sha256'])
        for controller,s in state['controllers'].items():
            path=out/'controller_snapshots'/(controller+'.json');atomic(path,s);evidence[str(path)]=sha(path)
            if s.get('complete_path'):evidence[s['complete_path']]=s['complete_sha256']
        for model in p['models']:
            error=None
            try:
                if model['kind']=='response':
                    if model['key'] in state['blocked_audits']:raise ValueError(json.dumps(state['blocked_audits'][model['key']]))
                    stages=state['controllers']['response']['stages'];audit=state['controllers']['response_audit']['stages'].get('audit_'+model['key'],{})
                    require(all(stages.get(s+'_'+model['key'],{}).get('status')=='PASS' for s in ('train','predict','score')) and audit.get('status')=='PASS',
                            'Response producer or independent audit did not actually PASS')
                rr,ee=copy_model(model,p,out,inputs_by_domain,selected);entries.extend(rr);evidence.update(ee)
            except Exception as exc:error={'type':type(exc).__name__,'message':str(exc)}
            models[model['key']]={'available':error is None,'reason':error}
        keys={e['key'] for e in entries}
        for e in entries:
            if e['reference_key'] and e['reference_key'] not in keys:
                e['reference_unavailable']=e['reference_key'];e['reference_key']=None
        atomic(out/'registry.json',{'schema':compare.SCHEMA,'predeclared_plan_sha256':sha(out/'plan.json'),'entries':entries})
        availability={'schema':SCHEMA+'_availability','models':models,'evidence_sha256':evidence,'at':now()}
        atomic(out/'availability.json',availability)
    comparison=None
    if entries:comparison=compare.run(out/'registry.json',out/'comparison',resamples=p['resamples'],seed=p['seed'])
    status='PASS' if all(v['available'] for v in availability['models'].values()) and all(x['status']=='PASS' for x in state['controllers'].values()) else 'PARTIAL' if entries else 'FAIL'
    lines=['# Matched source-test user simulator comparison','',f'Final status: **{status}**.','',p['source_test_scope']+'.',
        '', 'This is a fixed compute-budget matched test, not full source-test evaluation. Within each action its original natural class distribution is retained. The three native policies and four response controls were predeclared; no test score selects a checkpoint, threshold or included model.',
        '', '| Predeclared model | Eligible | Missing reason |','|---|---|---|']
    for k,v in availability['models'].items():lines.append(f"| {k} | {'yes' if v['available'] else 'NA'} | {str(v['reason'] or 'all required evidence passed').replace('|','/')} |")
    if comparison:lines+=['',(out/'comparison/report.md').read_text()]
    lines+=['','The earlier full-source controls retain their original larger denominators and are not mixed into this table. '+p['full_source_control_scope']+'.','']
    for key in CONTROL_KEYS:
        path=Path(p['base'])/'runs/response'/key/'evaluation/metrics.json'
        if path.exists():lines.append(f'- [{key}: retained original full-source metrics]({path})')
    lines+=['','Historical project model/method development may have inspected these original test pools; this supplement is not claimed as globally never-seen validation.',
            'Complete missing reasons and provenance: [availability.json](availability.json).','']
    text='\n'.join(lines);report=out/'report.md'
    if report.exists():require(report.read_text()==text,'Supplement report changed on resume')
    else:report.write_text(text)
    report_evidence={str(out/n):sha(out/n) for n in ('plan.json','PREPARED.json','registry.json','availability.json','report.md')}
    if (out/'comparison/COMPLETE').exists():report_evidence[str(out/'comparison/COMPLETE')]=sha(out/'comparison/COMPLETE')
    if append:append_report(report,p['anchor'],'User simulator matched source-test supplement',report_evidence,out/'append_transaction',root=root,allowed_base=p['base'])
    names=['plan.json','PREPARED.json','registry.json','availability.json','report.md']
    if append:names.append('append_transaction/audit.json')
    c={'schema':SCHEMA,'status':status,'at':now(),'registered_models':7,'eligible_models':sum(v['available'] for v in availability['models'].values()),
        'source_questions':30000,'registry_entries':len(entries),'files_sha256':{n:sha(out/n) for n in names},
        'evidence_sha256':{**evidence,**report_evidence},'exp_res_appended':append}
    atomic(out/'COMPLETE.json',c);return c


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('mode',choices=('prepare','once','watch'))
    ap.add_argument('--base',type=Path,default=BASE);ap.add_argument('--out',type=Path);ap.add_argument('--native-plan',type=Path)
    ap.add_argument('--native-controller',type=Path);ap.add_argument('--poll-seconds',type=float,default=30);a=ap.parse_args()
    out=(a.out or a.base/'runs/source_main_supplement').resolve()
    if a.mode=='prepare':prepare(a.base,out,native_plan=a.native_plan,native_controller=a.native_controller);print(json.dumps({'status':'PREPARED','out':str(out)}));return
    require((out/'PREPARED.json').exists(),'Prepare immutable supplement before launching native inference')
    with (out/'supplement.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:r=run(out)
            except Exception as exc:
                atomic(out/'ERROR.json',{'status':'FAIL','type':type(exc).__name__,'message':str(exc),'at':now()});raise
            print(json.dumps({k:r[k] for k in ('status','eligible_models','registry_entries','controllers') if k in r}),flush=True)
            if a.mode=='once' or r['status']!='WAITING':break
            time.sleep(max(1,min(a.poll_seconds,60)))


if __name__=='__main__':main()
