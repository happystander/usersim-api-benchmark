#!/usr/bin/env python3
"""Registered post-GPU config-alias recovery of the fixed six-scope index.

Only source-native and CE exact-config metadata guards/provenance routes are
superseded. Other producers, scientific comparisons, metrics and arms are fixed.
The old implementation is pinned and reused without mutating its namespace.
"""
from __future__ import annotations
import copy
from pathlib import Path
import finalize_baseline_stories as prior
import source_main_supplement_recovery_v3 as recovery
from recovery_consumer_runtime import isolated

# Read-only helpers retain their original implementation/global namespace.
for _name,_value in vars(prior).items():
    if not _name.startswith('__'):globals()[_name]=_value
SCHEMA='usersim_final_baseline_stories_v2_native_config_recovery'
ANCHOR='usersim-final-main-secondary-stories-20261023-native-config-recovery-v2'
CE_V3_REG_SCHEMA='matched_ce_source_gate_and_metadata_route_recovery_v3'
CE_REG_SCHEMA='matched_ce_evaluator_config_alias_recovery_v4'


def source_identity():
    paths=[Path(__file__),*[Path(__file__).with_name(n) for n in ('recovery_consumer_runtime.py','prepare_ce_control_campaign_v3.py',
        'prepare_ce_control_campaign_v4.py','ce_decider_adapter_v2.py','score_ce_tiger_v2.py')]]
    return {**prior.source_identity(),**recovery.source_identity(),**{str(p.resolve()):digest(p) for p in paths}}


def components(base):
    specs=copy.deepcopy(prior.components(base));r=Path(base)/'runs'
    for s in specs:
        if s['key']=='source_matched':
            s.update(directory=str(r/'source_main_supplement_recovery_v3'),producer='scripts/baselines/source_main_supplement_recovery_v3.py',anchor=recovery.ANCHOR,
                     controllers=[str(r/'campaign'/f'{k}_execution') for k in ('response','response_audit')]+[str(r/'campaign/source_native_execution_v3')])
        elif s['key']=='matched_ce':s['controllers']=[str(r/'campaign/joint_ce_control_execution_v4')]
    return specs


def prerequisites(base):
    base=Path(base);r=base/'runs';replace={
        str(r/'source_main_supplement_recovery_v2'/n):r/'source_main_supplement_recovery_v3'/n for n in ('plan.json','PREPARED.json','recovery_registration.json')}
    replace[str(r/'campaign/joint_ce_control_plan_v2.json')]=r/'campaign/joint_ce_control_plan_v4.json'
    return [replace.get(str(p),p) for p in prior.prerequisites(base)]+[
        r/'native_config_alias_recovery/STOPPED_CPU_CONSUMERS.json',r/'source_native_v3/ADAPTER_CPU_READY.json',
        r/'source_native_v3/registration.json',r/'campaign/source_native_plan_v3.json',r/'campaign/source_native_plan_v3.COMPLETE.json',
        r/'campaign/joint_ce_control_plan_v3.json',r/'joint_ce_control/CE_V3_RECOVERY_REGISTRATION.json',
        r/'campaign/joint_ce_control_plan_v4.COMPLETE.json',r/'joint_ce_control/CE_V4_RECOVERY_REGISTRATION.json',
        r/'audits/ce_evaluator_legacy_config_guard.json',r/'audits/ce_evaluator_legacy_config_guard.COMPLETE.json']


def validate_ce_v3_registration(base,verifier=None):
    base=Path(base);r=base/'runs';path=r/'joint_ce_control/CE_V3_RECOVERY_REGISTRATION.json';obj=read(path)
    old=r/'campaign/joint_ce_control_plan_v2.json';new=r/'campaign/joint_ce_control_plan_v3.json'
    require(obj.get('schema')==CE_V3_REG_SCHEMA and obj.get('status')=='PASS' and obj['technical_gate_and_metadata_routes_only'] is True and
            obj['all_gpu_recipes_unchanged'] is True and obj['old_ce_attempts']==0 and
            obj['old_plan_path']==str(old) and obj['new_plan_path']==str(new) and obj['old_plan_sha256']==digest(old) and obj['new_plan_sha256']==digest(new),'CE V3 does not bind the pure technical source gate recovery')
    before=read(old);after=read(new);changed=validate_ce_stage_routes(before,after,base)
    require(set(obj['changed_cpu_stages'])==changed,'CE registration does not list its exact five metadata/gate changes')
    if verifier:
        for p in (path,old,new):verifier.pin(str(p),digest(p),p.parent)
        verifier.mapping(obj.get('evidence_sha256',{}),path.parent)
    return obj


def ce_v4_additions(base):
    """Fixed technical runtime closure, supplemented by exact CPU receipt pins."""
    names=('ce_decider_adapter_v2.py','score_ce_tiger_v2.py','prepare_ce_control_campaign_v4.py','native_decider_adapter_v2.py','native_decider_adapter_v3.py')
    paths=[ROOT/'scripts/baselines'/n for n in names]
    return {str(p):digest(p) for p in paths}


def validate_ce_registration(base,verifier=None):
    validate_ce_v3_registration(base,verifier)
    r=Path(base)/'runs';path=r/'joint_ce_control/CE_V4_RECOVERY_REGISTRATION.json';obj=read(path)
    old=r/'campaign/joint_ce_control_plan_v3.json';new=r/'campaign/joint_ce_control_plan_v4.json'
    require(obj.get('schema')==CE_REG_SCHEMA and obj.get('status')=='PASS' and obj['old_ce_attempts']==0 and
        obj['all_training_stages_unchanged'] is True and obj['inference_only_guard_and_provenance_changed'] is True and obj['scientific_protocol_unchanged'] is True and
        obj['old_plan_path']==str(old) and obj['new_plan_path']==str(new) and obj['old_plan_sha256']==digest(old) and obj['new_plan_sha256']==digest(new),'CE V4 must be an explicit before-training technical guard recovery')
    before=read(old);after=read(new);changed=validate_ce_v4_stage_routes(before,after,base)
    require(len(obj['changed_stages'])==261 and set(obj['changed_stages'])==changed and obj['unchanged_stage_count']==11,'CE V4 registration changed the fixed scope')
    required_names={str(Path(p).relative_to(ROOT)) for p in ce_v4_additions(base)}
    require(obj['source_sha256']==after['source_sha256'] and len(obj['source_additions'])==5 and set(obj['source_additions'])==required_names and
        obj['changed_stage_counts']==dict(inference=208,tiger_scorer=48,epoch_seal=4,core_gate=1) and obj['all_scientific_arguments_unchanged'] is True and
        obj['scientific_metric_schemas_unchanged'] is True and obj['runtime_evaluator_schema']=='matched_ce_same_kl_native_input_only_evaluation_v2_exact_config_guard' and
        obj['old_v3_controller_namespace_absent'] is True and not (r/'campaign/joint_ce_control_execution_v3').exists() and
        obj['prior_prepared_registration']==dict(path=str(r/'joint_ce_control/CE_V3_RECOVERY_REGISTRATION.json'),sha256=digest(r/'joint_ce_control/CE_V3_RECOVERY_REGISTRATION.json')),
        'CE V4 runtime/ancestor/source/scientific identity differs')
    guard=obj['guard_change'];require(guard['gt_filename_deny_priority'] is True and guard['whole_directory_permission'] is False and
        guard['initial_default_gt_and_public_roots_deny'] is True and guard['native_forward_loader_and_probability_math_unchanged'] is True,'CE V4 no longer represents the narrow exact-file metadata guard recovery')
    prepared=new.with_suffix('.COMPLETE.json');ps=read(prepared)
    require(ps['schema']==CE_REG_SCHEMA+'_prepared' and ps['status']=='PASS' and ps['n_stages']==272 and ps['plan_sha256']==digest(new) and
        ps['registration_sha256']==digest(path) and ps['source_sha256']==after['source_sha256'],'CE V4 plan/registration not sealed')
    if verifier:
        for p in (path,old,new,prepared):verifier.pin(str(p),digest(p),p.parent)
        verifier.mapping(obj.get('evidence_sha256',{}),path.parent)
    return obj


def validate_ce_v4_stage_routes(before,after,base):
    require(set(before)==set(after) and {k:v for k,v in before.items() if k not in ('stages','source_sha256')}==
        {k:v for k,v in after.items() if k not in ('stages','source_sha256')},'CE V4 top-level scientific protocol/resources changed')
    require(after['source_sha256']=={**before['source_sha256'],**ce_v4_additions(base)},'CE V4 closure changes beyond the exact technical runtime/receipt additions')
    a={s['key']:s for s in before['stages']};b={s['key']:s for s in after['stages']}
    domains=('amazon_industrial','amazon_games','amazon_office')
    infer={f'ood_epoch{e}_{i}' for e in range(1,5) for i in range(4)}|{f'tiger_epoch{e}_{d}_{v}_{split}_{i}' for e in range(1,5) for d in domains for v in ('A','C') for split in ('validation','test') for i in range(4)}
    score={f'score_epoch{e}_{d}_{v}_{split}' for e in range(1,5) for d in domains for v in ('A','C') for split in ('validation','test')}
    barriers={f'epoch{e}_evaluated' for e in range(1,5)};changed=infer|score|barriers|{'verify_core_terminal'}
    require(len(a)==len(b)==272 and list(a)==list(b) and changed<=set(a),'CE V4 missing/reordered fixed272 stages')
    require(len(infer)==208 and len(score)==48 and len(changed)==261,'Internal CE V4 scope mismatch')
    for key,previous in a.items():
        expected=copy.deepcopy(previous)
        if key not in changed:
            require(b[key]==expected,'CE V4 changed a training/gang/OOD scoring/final-report stage');continue
        argv=expected['argv']
        if key in infer:
            old,new='ce_decider_adapter.py','ce_decider_adapter_v2.py';require(expected['resource']=='gpu','CE inference must retain its original GPU resource')
        elif key in score:
            old,new='score_ce_tiger.py','score_ce_tiger_v2.py';require(expected['resource']=='cpu','CE scoring resource changed')
        else:
            old='prepare_ce_control_campaign_v3.py' if key=='verify_core_terminal' else 'prepare_ce_control_campaign_v2.py'
            new='prepare_ce_control_campaign_v4.py';require(expected['resource']=='cpu','CE metadata route resource changed')
        old_path=str(ROOT/'scripts/baselines'/old);require(argv.count(old_path)==1,'Unexpected exact CE V4 prior runtime route')
        argv[argv.index(old_path)]=str(ROOT/'scripts/baselines'/new)
        if key in barriers:
            i=argv.index('--plan')+1;require(argv[i]==str(Path(base)/'runs/campaign/joint_ce_control_plan_v3.json'),'CE V4 prior barrier plan differs')
            argv[i]=str(Path(base)/'runs/campaign/joint_ce_control_plan_v4.json')
        require(b[key]==expected,'CE V4 changes input/weights/UIDs/batching/temperature/dependencies or other scientific recipe')
    return changed


def validate_ce_stage_routes(before,after,base):
    require(set(before)==set(after) and {k:v for k,v in before.items() if k not in ('stages','source_sha256')}==
            {k:v for k,v in after.items() if k not in ('stages','source_sha256')},'CE top-level scientific protocol/resources changed')
    helper=ROOT/'scripts/baselines/prepare_ce_control_campaign_v3.py'
    require(after['source_sha256']=={**before['source_sha256'],str(helper):digest(helper)},'CE recovery source closure may only add its exact technical helper')
    a={s['key']:s for s in before['stages']};b={s['key']:s for s in after['stages']};r=Path(base)/'runs'
    changed={'verify_core_terminal',*[f'epoch{e}_evaluated' for e in range(1,5)]}
    require(len(a)==len(b)==272 and list(a)==list(b) and changed<=set(a),'CE fixed-stage budget/order changed')
    require(all(a[k]==b[k] for k in a if k not in changed),'CE repair changes a scientific/training/inference/report stage')
    for epoch in range(1,5):
        key=f'epoch{epoch}_evaluated';expected=copy.deepcopy(a[key]);argv=expected['argv'];require(expected['resource']=='cpu' and '--plan' in argv,'Unexpected old CE barrier command')
        require(argv[argv.index('--plan')+1]==str(r/'campaign/joint_ce_control_plan_v2.json'),'Unexpected old CE barrier plan')
        argv[argv.index('--plan')+1]=str(r/'campaign/joint_ce_control_plan_v3.json')
        require(b[key]==expected,'CE repair changes more than the exact epoch metadata plan route')
    expected=copy.deepcopy(a['verify_core_terminal']);argv=expected['argv'];old=str(ROOT/'scripts/baselines/prepare_ce_control_campaign_v2.py')
    require(expected['resource']=='cpu' and argv.count(old)==1,'Unexpected old CE readiness command')
    argv[argv.index(old)]=str(ROOT/'scripts/baselines/prepare_ce_control_campaign_v3.py')
    original_ready=expected.pop('ready_files');actual=copy.deepcopy(b['verify_core_terminal']);new_ready=actual.pop('ready_files')
    ready=[str(r/'source_main_supplement_recovery_v3/COMPLETE.json') if p==str(r/'source_main_supplement_recovery_v2/COMPLETE.json') else p for p in original_ready]
    ready.append(str(r/'source_main_supplement_recovery_v3/RECOVERY_COMPLETE.json'))
    require(actual==expected and len(new_ready)==len(ready) and set(new_ready)==set(ready),'CE readiness repair may only change the source dependency and exact implementation route')
    return changed


def validate_source_recovery(verifier,directory,base):
    directory=Path(directory);plan=recovery.verify_plan(directory);reg=read(directory/'recovery_registration.json')
    technical=verifier.seal(directory,'RECOVERY_COMPLETE.json',schema=recovery.REG_SCHEMA+'_complete')
    aggregate=read(directory/'COMPLETE.json')
    require(technical['aggregate_complete_sha256']==digest(directory/'COMPLETE.json') and
            technical['registration_sha256']==digest(directory/'recovery_registration.json') and technical['mapping_sha256']==digest(Path(base)/'runs/source_native_v3/producer_mapping.json') and
            technical['implementation_revision']==recovery.REVISION and technical['eligible_models']==aggregate['eligible_models']==7 and
            technical['registry_entries']==aggregate['registry_entries']==10 and aggregate['status']=='PASS','Recovered source must complete the full fixed scope, never silent failed-model NA')
    recovery.verify_mapping(plan)
    verifier.mapping(reg['evidence_sha256'],directory)
    for p in (directory/'recovery_registration.json',directory/'RECOVERY_COMPLETE.json',Path(base)/'runs/source_native_v3/producer_mapping.json',Path(base)/'runs/source_native_v3/COMPLETE.json'):
        verifier.pin(str(p),digest(p),directory)
    return reg


def inspect_component(spec):
    if spec['key']=='source_matched':
        directory=Path(spec['directory'])
        if (directory/'COMPLETE.json').exists() and not (directory/'RECOVERY_COMPLETE.json').exists():
            failures=[str(p) for p in directory.glob('*ERROR.json') if read(p).get('status')=='FAIL']
            return dict(key=spec['key'],title=spec['title'],terminal=False,status='NEEDS_RECOVERY' if failures else 'WAITING',
                        failures=failures,reason='Scientific seal exists; waiting for mandatory full-scope technical recovery seal')
    return prior.inspect_component(spec)


def deep_ce(spec,verifier,base,root):
    """Same frozen CE report/barrier contract, only the registered plan V3 differs."""
    directory=Path(spec['directory']);validate_ce_registration(base,verifier)
    seal=verifier.seal(directory,spec['marker'],schema=spec['schema'],statuses=spec['statuses'],required=required_payloads('matched_ce'))
    require(seal.get(spec['append_flag']) is True and 'append_transaction/audit.json' in seal['files_sha256'],'CE lacks its audited canonical append')
    result=dict(key=spec['key'],title=spec['title'],scientific_status=seal['status'],report=str(directory/'report.md'),marker=str(directory/spec['marker']),marker_sha256=digest(directory/spec['marker']),overview={})
    data=read(directory/'comparison.json');require(data.get('schema')==spec['schema'] and data.get('status')==seal['status'] and set(data['epochs'])=={'1','2','3','4'},'CE report is missing fixed epochs/status')
    counts={'amazon_industrial':{'validation':4532,'test':4533},'amazon_games':{'validation':6142,'test':6142},'amazon_office':{'validation':4866,'test':4866}}
    expected={(d,v,s) for d in counts for v in ('A','C') for s in ('validation','test')}
    for epoch in range(1,5):
        folder=directory.parent/f'epoch_evaluations/epoch{epoch}'
        barrier=verifier.seal(folder,schema='matched_ce_epoch_evaluations_complete_v1',required=('metrics_index.json',));idx=read(folder/'metrics_index.json')
        require(idx.get('schema')=='matched_ce_epoch_evaluation_index_v1' and idx['status']=='PASS' and idx['epoch']==barrier['epoch']==epoch,'CE barrier epoch differs')
        progress=idx['checkpoint']['progress'];require(progress['update']==2590*epoch and progress['questions_seen']==124316*epoch and progress['epoch_endpoint'] is True,'CE checkpoint budget differs')
        tiger=idx['tiger'];require(len(tiger)==12 and {(r['domain'],r['variant'],r['split']) for r in tiger}==expected and
            all(r['n_questions']==counts[r['domain']][r['split']] for r in tiger) and sum(r['n_questions'] for r in tiger)==62162,'CE TIGER denominator differs')
        require(idx['ood']['metrics']['n_questions']==31695,'CE OOD denominator differs')
        require(idx['plan']['path']==str(Path(base)/'runs/campaign/joint_ce_control_plan_v4.json') and idx['plan']['sha256']==digest(idx['plan']['path']),'CE epoch uses another campaign plan')
        require(idx['source_sha256']==read(idx['plan']['path'])['source_sha256'],'CE epoch did not retain the exact V4 runtime closure')
        verifier.mapping(idx['source_sha256'],folder)
        verifier.pin(str(Path(idx['checkpoint']['path'])/'COMPLETE'),idx['checkpoint']['complete_sha256'],folder)
        for entry in [idx['ood']['metrics']]+[r[k] for r in tiger for k in ('metrics','complete')]:verifier.pin(entry['path'],entry['sha256'],folder)
    execution=verifier.seal(directory.parent/'final_report_execution',schema='matched_ce_final_report_execution_v1',required=('report_execution.json',))
    require(execution['status']=='PASS' and execution['scientific_report_status']==seal['status'],'CE execution upgrades scientific status')
    payload=read(directory.parent/'final_report_execution/report_execution.json')
    require(payload.get('schema')=='matched_ce_final_report_execution_v1' and payload.get('status')=='PASS' and payload['scientific_partial_status_preserved'] is True and
        payload['scientific_report_status']==seal['status'] and payload['report_complete']==dict(path=str(directory/'COMPLETE.json'),sha256=digest(directory/'COMPLETE.json')) and
        payload['safeappend_audit']==dict(path=str(directory/'append_transaction/audit.json'),sha256=digest(directory/'append_transaction/audit.json')),'CE execution does not bind its scientific report')
    verifier.pin(str(directory.parent/'final_report_execution/COMPLETE.json'),digest(directory.parent/'final_report_execution/COMPLETE.json'),directory)
    result['overview']=dict(epochs=[1,2,3,4],ood_per_epoch=31695,tiger_query_cohorts_per_epoch=62162,status_source='scientific report, never execution PASS',technical_gate_and_evaluator_revision='v4',ce_runtime='matched_ce_same_kl_native_input_only_evaluation_v2_exact_config_guard')
    result['append_audit']=validate_append(verifier,directory/'report.md',directory/spec['append'],spec['anchor'],root)
    return result


def deep_component(spec,verifier,base,root):
    if spec['key']=='matched_ce':return deep_ce(spec,verifier,base,root)
    if spec['key']=='source_matched':
        result=isolated(prior.deep_component,{'validate_source_recovery':validate_source_recovery})(spec,verifier,base,root)
        result['overview']['effective_revision']=recovery.REVISION
        return result
    return prior.deep_component(spec,verifier,base,root)


def report_text(index):
    return prior.report_text(index)+'\n恢复说明：本版显式引用GPU尝试后配置别名修复的source V3、复用的v8 V2及新的SFT/RL V3输出；八个旧失败与CPU停止凭据均保留。CE V4显式替换未启动的评测guard及对应评分/封存入口，只批准同SHA的精确配置文件，训练阶段、目标、数据、预算、概率计算及全部四轮评测不变。未将失败模型NA当成原计划完成。\n'


# Isolate each reused entry point; dependencies resolve to this honest revision.
def _entry(function):
    return isolated(function,dict(SCHEMA=SCHEMA,ANCHOR=ANCHOR,source_identity=source_identity,components=components,prerequisites=prerequisites,
        verify_recipe=verify_recipe,inspect_component=inspect_component,status=status,deep_component=deep_component,report_text=report_text))


def prepare(base=BASE,out=None,*,root=ROOT):
    validate_ce_registration(base)
    return _entry(prior.prepare)(base,out or Path(base)/'runs/final_stories_v2',root=root)


def verify_recipe(out):return _entry(prior.verify_recipe)(out)
def status(out):return _entry(prior.status)(out)
def finalize(out,*,append=False):return _entry(prior.finalize)(out,append=append)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','status','finalize','watch'))
    p.add_argument('--base',type=Path,default=BASE);p.add_argument('--out',type=Path);p.add_argument('--append',action='store_true');p.add_argument('--poll-seconds',type=float,default=30)
    a=p.parse_args(argv);out=(a.out or a.base/'runs/final_stories_v2').resolve();require(0<a.poll_seconds<=30,'Polling interval at most30seconds')
    if a.mode=='prepare':prepare(a.base,out);print('PREPARED');return 0
    with (out/'master.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:result=status(out)[1] if a.mode=='status' else finalize(out,append=a.append)
            except Exception as exc:
                atomic(out/'ERROR.json',dict(schema=SCHEMA+'_error',status='FAIL',at=now(),type=type(exc).__name__,message=str(exc)));raise
            print(json.dumps({k:result[k] for k in ('status','scientific_status','waiting_for','needs_recovery') if k in result}),flush=True)
            if a.mode!='watch' or result['status']!='WAITING':return 1 if result['status']=='NEEDS_RECOVERY' else 0
            time.sleep(a.poll_seconds)


if __name__=='__main__':raise SystemExit(main())
