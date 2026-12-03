"""Explicit CPU-auditor repair registration for the unchanged matched benchmark.

The original sealed supplement and failed controller are retained. Only its
native producer plan/controller and CPU proof are superseded. Every GPU command,
model identity, UID selection, probability recipe and scoring rule must remain
identical. The frozen supplement engine operates on a new registered directory.
"""
from __future__ import annotations
import argparse
import copy
import fcntl
import json
from pathlib import Path
import time
import source_main_supplement as original
from compile_native_source_test import BASE,ROOT,atomic,read,sha,require,now


def unchanged_gpu_recipes(before,after):
    def recipes(plan):
        stages={s['key']:s for s in plan['stages'] if s['resource']=='gpu'}
        require(len(stages)==15,'Repair must retain3validation smoke plus12production GPU stages')
        return {key:{k:stage.get(k) for k in ('resource','argv','env','workdir')}
                for key,stage in stages.items()}
    require(recipes(before)==recipes(after),'CPU audit repair changes a GPU model/data/inference recipe')
    return {'status':'PASS','gpu_stage_count':15,'gpu_commands_and_environments_bitidentical':True,
            'scoring_models_selection_and_bootstrap_unchanged':True}


def prepare(base,out, *, previous=None,native_plan=None,native_controller=None,cpu_audit=None):
    base,out=Path(base).resolve(),Path(out).resolve()
    previous=Path(previous or base/'runs/source_main_supplement').resolve()
    native_plan=Path(native_plan or base/'runs/campaign/source_native_plan_v2.json').resolve()
    native_controller=Path(native_controller or base/'runs/campaign/source_native_execution_v2').resolve()
    cpu_audit=Path(cpu_audit or base/'runs/source_native/cohort_audit_v2').resolve()
    require(out.is_relative_to(base) and out!=previous,'Recovery must use a separate data3 output')
    old=original.verify_plan(previous);old_spec=old['controllers']['native'];old_plan=read(old_spec['plan_path'])
    fixed=read(native_plan);original.validate_native_plan(fixed,base);recipe=unchanged_gpu_recipes(old_plan,fixed)
    old_controller=Path(old_spec['directory']);state=read(old_controller/'status.json')
    require(state['plan_sha256']==old_spec['plan_sha256'],'Old failed state belongs to another producer plan')
    require(state['stages'].get('verify_compiled_cohort',{}).get('status')=='FAIL','Recovery lacks the declared failed CPU auditor')
    gpu_keys=[stage['key'] for stage in old_plan['stages'] if stage['resource']=='gpu']
    require(all(not state['stages'][key].get('attempts') for key in gpu_keys),
            'Repair registration cannot claim pre-inference scope after GPU attempts')
    stop=read(old_controller/'STOPPED_FOR_AUDIT_FIX.json')
    require(stop['all_gpu_attempts_absent'] is True,'Missing explicit pre-GPU failed-controller stop evidence')
    audit=read(cpu_audit/'audit.json');audit_seal=read(cpu_audit/'COMPLETE.json')
    require(audit['status']=='PASS' and audit.get('test_labels_read') is False and audit.get('n_rows')==30000,
            'Replacement CPU auditor must actually pass the complete fixed30000 cohort')
    require(audit_seal['status']=='PASS' and audit_seal['audit_sha256']==sha(cpu_audit/'audit.json'),
            'Replacement CPU audit is not sealed')
    evidence={str(p):sha(p) for p in [previous/'plan.json',previous/'PREPARED.json',
        old_controller/'status.json',old_controller/'STOPPED_FOR_AUDIT_FIX.json',
        old_controller/'stages/verify_compiled_cohort/run.log',native_plan,
        cpu_audit/'audit.json',cpu_audit/'COMPLETE.json',Path(__file__).resolve(),
        Path(__file__).with_name('prepare_source_native_campaign_v2.py')]}
    registration={'schema':'usersim_source_main_cpu_recovery_registration_v1','status':'PASS',
        'previous_supplement_directory':str(previous),'previous_supplement_plan_sha256':sha(previous/'plan.json'),
        'previous_failed_controller':str(old_controller),'old_controller_terminal_complete_required':False,
        'failure':'CPU cohort auditor attempted to rehash public UID selector after its strict read guard was installed; no GPU attempt occurred',
        'repair':'Compute already-registered public selector SHA before installing the unchanged GT guard; preserve all GPU recipes',
        'recipe_equality':recipe,'all_gpu_attempts_absent_before_repair':True,
        'models_and_uids_and_checkpoint_choices_unchanged':True,'no_new_test_scores_used_for_repair':True,
        'replacement_native_plan':str(native_plan),'replacement_native_plan_sha256':sha(native_plan),
        'replacement_controller':str(native_controller),'replacement_cpu_audit':str(cpu_audit),
        'replacement_cpu_audit_sha256':sha(cpu_audit/'audit.json'),'evidence_sha256':evidence,'registered_at':now()}
    out.mkdir(parents=True,exist_ok=True);rp=out/'recovery_registration.json'
    if rp.exists():
        registered=read(rp);registration['registered_at']=registered['registered_at']
        require(registration==registered,'Recovery registration changed')
    else:atomic(rp,registration)
    plan=copy.deepcopy(old);plan['controllers']['native']={'directory':str(native_controller),
        'plan_path':str(native_plan),'plan_sha256':sha(native_plan)}
    plan['evidence_sha256'].update(evidence);plan['evidence_sha256'][str(rp)]=sha(rp)
    plan['recovery_registration']={'path':str(rp),'sha256':sha(rp)}
    plan['source_test_scope']+=('. CPU-auditor-only recovery with identical GPU/model/UID recipes; '
                               '[explicit recovery registration](recovery_registration.json)')
    plan['anchor']=old['anchor']+'-cpu-audit-recovery-v2';plan['prepared_at']=registration['registered_at']
    pp=out/'plan.json'
    if pp.exists():require(read(pp)==plan,'Effective recovery plan changed')
    else:atomic(pp,plan)
    marker={'status':'PASS','plan_sha256':sha(pp),'predeclared_models':7,
            'original_predeclaration_preserved':True,'recovery_registration_sha256':sha(rp)}
    if (out/'PREPARED.json').exists():require(read(out/'PREPARED.json')==marker,'Recovery preparation marker changed')
    else:atomic(out/'PREPARED.json',marker)
    original.verify_plan(out);return registration


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','once','watch'))
    p.add_argument('--base',type=Path,default=BASE);p.add_argument('--out',type=Path)
    p.add_argument('--previous',type=Path);p.add_argument('--native-plan',type=Path)
    p.add_argument('--native-controller',type=Path);p.add_argument('--cpu-audit',type=Path)
    p.add_argument('--poll-seconds',type=float,default=30);a=p.parse_args()
    out=(a.out or a.base/'runs/source_main_supplement_recovery_v2').resolve()
    if a.mode=='prepare':
        prepare(a.base,out,previous=a.previous,native_plan=a.native_plan,native_controller=a.native_controller,cpu_audit=a.cpu_audit)
        print(json.dumps({'status':'PREPARED','out':str(out)}));return
    require((out/'PREPARED.json').exists(),'Seal repair registration before native inference starts')
    with (out/'supplement.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:result=original.run(out)
            except Exception as exc:
                atomic(out/'ERROR.json',{'status':'FAIL','type':type(exc).__name__,'message':str(exc),'at':now()});raise
            print(json.dumps({k:result[k] for k in ('status','eligible_models','registry_entries','controllers') if k in result}),flush=True)
            if result['status']!='WAITING' or a.mode=='once':return
            time.sleep(max(1,min(60,a.poll_seconds)))


if __name__=='__main__':main()
