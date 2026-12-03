#!/usr/bin/env python3
"""Matched4-epoch CE control: four-GPU segments and complete fixed-epoch tests."""
from __future__ import annotations
import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/baselines'),str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'vendor/decider')]
import run_campaign_v2 as scheduler
import run_ce_four_gpu_job as gang
import train_sidreasoner_joint_ce_control as trainer

BASE=scheduler.SHARED
OUT=BASE/'runs/joint_ce_control'
PLAN=BASE/'runs/campaign/joint_ce_control_plan_v2.json'
OWN=Path(__file__).resolve()
PYTHON=BASE/'envs/response/bin/python'
DOMAINS=('amazon_industrial','amazon_games','amazon_office')
COUNTS={'amazon_industrial':{'validation':4532,'test':4533},'amazon_games':{'validation':6142,'test':6142},'amazon_office':{'validation':4866,'test':4866}}
OOD_COUNTS={'kuairand':4000,'kuairec':4800,'mind':4000,'tenrec':2400,
    'amazon_movies':3510,'amazon_books':2985,'google_local_2021_new_york':10000}
SCHEMA='matched_ce_four_epoch_campaign_v2_generic_completion_compatibility'
CORE_MARKERS=(
    (BASE/'runs/proper_score_external/COMPLETE.json','usersim_public_probability_fidelity_supplement_v1'),
    (BASE/'runs/source_main_supplement_recovery_v2/COMPLETE.json','usersim_source_matched_supplement_v1'),
    (BASE/'runs/reranker_controls/execution/COMPLETE.json',scheduler.STATE_SCHEMA))


def read(path):return scheduler.read(path)
def sha(path):return scheduler.digest(path)
def atomic(path,value):return scheduler.atomic_json(path,value)
def require(value,message):
    if not value:raise ValueError(message)
def pin(path):return {'path':str(Path(path).resolve()),'sha256':sha(path)}
def locked_json(path,payload):
    path=Path(path)
    if path.exists():require(read(path)==payload,'Immutable CE declaration changed: '+str(path))
    else:atomic(path,payload)


def source_pins():
    ce=importlib.import_module('ce_decider_adapter')
    report=importlib.import_module('report_joint_ce_control')
    files={ROOT/name for name in ce.source_identity()}
    files.update(Path(name) for name in report.source_identity())
    files.update({OWN,Path(gang.__file__).resolve(),Path(scheduler.__file__).resolve(),
        ROOT/'scripts/baselines/prepare_ce_control_campaign.py',
        ROOT/'scripts/baselines/score_ce_tiger.py',ROOT/'scripts/baselines/score_fixed_tiger_controls.py',
        ROOT/'scripts/baselines/rerank_fixed_tiger.py',ROOT/'scripts/baselines/metrics.py',
        ROOT/'scripts/baselines/compile_native_tiger.py',ROOT/'scripts/baselines/compile_native_source_test.py',
        ROOT/'scripts/baselines/report_joint_ce_control.py'})
    # These CPU receipts contain no heldout response records and are immutable
    # pre-training evidence. Pin them as well as every executable dependency.
    files.update({OUT/'TRAINER_CPU_PREPARED.json',OUT/'EVALUATOR_CPU_READY.json',OUT/'REPORT_CPU_READY.json',
        BASE/'runs/native_tiger/CPU_READY.json',BASE/'runs/native_tiger/COMPLETE.json',
        BASE/'runs/native_ood_test/READY.json',BASE/'runs/native_ood_test/COMPLETE.json'})
    return {str(path):sha(path) for path in sorted(files)}


def train_inputs(cfg):
    paths={str(Path(cfg['protocol']).resolve()):cfg['control_protocol_sha256'],
        str(Path(cfg['matched_rl_config_path']).resolve()):cfg['matched_rl_config_sha256'],
        str(Path(cfg['data'])/'manifest.json'):cfg['data_sha256'],
        str(Path(cfg['data'])/'COMPLETE'):cfg['data_complete_sha256'],
        str(Path(cfg['model_lock']).resolve()):cfg['model_lock_sha256']}
    paths.update({str(Path(cfg['init_adapter'])/name):expected for name,expected in cfg['init_adapter_identity']['files_sha256'].items()})
    paths.update({str(Path(cfg['model'])/name):expected for name,expected in cfg['base_files_sha256'].items()})
    return paths


def job_spec(cfg,out,name,epoch,*,smoke=False,updates=0,require_resume=False,sources=None):
    target=updates if smoke else epoch*2590
    lower=2 if smoke and require_resume else max(0,(epoch-1)*2590) if require_resume else 0
    return {'schema':gang.SCHEMA,'name':name,'physical_gpus':list(gang.GPUS),'epoch':epoch,
        'smoke':smoke,'stop_after_updates':updates,'expected_update':target,
        'require_resume':require_resume,'minimum_resume_update':lower,
        'train_out':str(out/('smoke' if smoke else 'train')),'out':str(out/'gang'/name),
        **{key:cfg[key] for key in ('model','model_lock','init_adapter','data','protocol')},
        'source_sha256':sources or source_pins(),'inputs_sha256':train_inputs(cfg)}


def cohort_location(out,epoch,domain,variant,split):
    return out/'eval'/f'epoch{epoch}'/'tiger_sid'/domain/variant/split


def build_plan(cfg,out,plan_path,sources):
    """No metric values enter this fixed DAG or any model choice."""
    out,plan_path=Path(out).resolve(),Path(plan_path).resolve();stages=[];jobs={}
    common={'workdir':str(ROOT),'env':{'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
        'TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1',
        'FLASHINFER_WORKSPACE_BASE':str(BASE/'cache/flashinfer_workspace'),
        'CUDA_CACHE_PATH':str(BASE/'cache/cuda')},'max_retries':0}
    def stage(key,resource,argv,deps,ready,complete):
        stages.append({**common,'key':key,'resource':resource,'argv':list(map(str,argv)),
            'dependencies':deps,'ready_files':ready,'complete_files':list(map(str,complete))})
    def segment(name,epoch,deps,*,smoke=False,updates=0,require_resume=False):
        job=job_spec(cfg,out,name,epoch,smoke=smoke,updates=updates,require_resume=require_resume,sources=sources)
        gang.validate_job(job);path=out/'jobs_v2'/(name+'.json');jobs[str(path)]=job
        checkpoint=Path(job['train_out'])/'checkpoints'/f"step_{job['expected_update']:08d}"
        stage(name,'cpu',[PYTHON,'-B',gang.SELF,'--job',path],deps,[str(path)],
            # The helper COMPLETE cryptographically binds epoch_marker.json.
            # Its original trainer status is epoch_ready/smoke_finished, which
            # is deliberately not reinterpreted as a V2 producer PASS marker.
            [Path(job['out'])/'COMPLETE.json',checkpoint/'COMPLETE'])
    gate=out/'core_terminal_gate'
    stage('verify_core_terminal','cpu',[PYTHON,'-B',OWN,'verify-core','--out',out],[],
        [str(path) for path,_ in CORE_MARKERS],[gate/'COMPLETE.json',gate/'terminal_jobs.json'])
    segment('smoke_first2',1,['verify_core_terminal'],smoke=True,updates=2)
    segment('smoke_resume4',1,['smoke_first2'],smoke=True,updates=4,require_resume=True)
    for epoch in range(1,5):
        predecessor='smoke_resume4' if epoch==1 else f'epoch{epoch-1}_evaluated'
        train_key=f'train_epoch{epoch}';segment(train_key,epoch,[predecessor],require_resume=epoch>1)
        checkpoint=out/'train/checkpoints'/f'step_{2590*epoch:08d}'
        infer_keys=[];metric_keys=[];ood_out=out/'ood'/f'epoch{epoch}'
        for index in range(4):
            destination=ood_out/f'shard{index}';key=f'ood_epoch{epoch}_{index}';infer_keys.append(key)
            stage(key,'gpu',[PYTHON,'-B',ROOT/'scripts/baselines/ce_decider_adapter.py',
                '--compiled',BASE/'runs/native_ood_test','--shard-index',index,'--adapter',checkpoint,
                '--epoch',epoch,'--out',destination,'--device','cuda:0','--batch-rows',12,'--batch-tokens',100480,'--resume'],
                [train_key],[pin(BASE/'runs/native_ood_test/READY.json'),pin(BASE/'runs/native_ood_test/COMPLETE.json')],
                [destination/'COMPLETE',destination/'predictions.jsonl'])
        key=f'score_ood_epoch{epoch}';metric_keys.append(key)
        stage(key,'cpu',[PYTHON,'-B',ROOT/'scripts/baselines/metrics.py','--inputs',BASE/'runs/data/test/inputs.jsonl',
            '--labels',BASE/'runs/data/test/labels.jsonl','--predictions',
            *(ood_out/f'shard{i}/predictions.jsonl' for i in range(4)),'--out',ood_out/'metrics.json'],
            list(infer_keys),[pin(BASE/'runs/data/test/READY.json')],[ood_out/'metrics.json'])
        for domain in DOMAINS:
            for variant in ('A','C'):
                for split in ('validation','test'):
                    compiled=BASE/'runs/native_tiger'/domain/variant/split
                    native=ROOT/'data/processed/sidreasoner_domain_rl_rank_curriculum_20261018/eval'/variant/split/domain
                    labels=(ROOT/'runs/sidreasoner_tiger_decider_20261015/labels/test'/domain if split=='test' else
                        ROOT/'data/processed/sidreasoner_domain_rl_var_k_20261016/labels/validation'/domain)
                    destination=cohort_location(out,epoch,domain,variant,split);keys=[]
                    for index in range(4):
                        key=f'tiger_epoch{epoch}_{domain}_{variant}_{split}_{index}';keys.append(key);infer_keys.append(key)
                        stage(key,'gpu',[PYTHON,'-B',ROOT/'scripts/baselines/ce_decider_adapter.py',
                            '--compiled',compiled,'--shard-index',index,'--adapter',checkpoint,'--epoch',epoch,
                            '--out',destination/f'shard{index}','--device','cuda:0','--batch-rows',12,'--batch-tokens',100480,'--resume'],
                            [train_key],[pin(compiled/'READY.json'),pin(compiled/'COMPLETE.json')],
                            [destination/f'shard{index}/COMPLETE',destination/f'shard{index}/predictions.jsonl'])
                    key=f'score_epoch{epoch}_{domain}_{variant}_{split}';metric_keys.append(key)
                    stage(key,'cpu',[PYTHON,'-B',ROOT/'scripts/baselines/score_ce_tiger.py','--compiled',compiled,
                        '--native',native,'--evaluation',destination,'--labels',labels,'--epoch',epoch,'--domain',domain,
                        '--variant',variant,'--split',split,'--out',destination/'metrics','--resamples',1000],keys,
                        [pin(native/'manifest.json'),pin(native/'COMPLETE'),pin(labels/'manifest.json'),pin(labels/'COMPLETE')],
                        [destination/'metrics/COMPLETE',destination/'metrics/metrics.json'])
        barrier=out/'epoch_evaluations'/f'epoch{epoch}'
        stage(f'epoch{epoch}_evaluated','cpu',[PYTHON,'-B',OWN,'seal-epoch','--out',out,'--plan',plan_path,'--epoch',epoch],
            metric_keys,[],[barrier/'COMPLETE.json',barrier/'metrics_index.json'])
    stage('final_report','cpu',[PYTHON,'-B',OWN,'finalize-report','--out',out],
        [f'epoch{epoch}_evaluated' for epoch in range(1,5)],[],[out/'final_report_execution/COMPLETE.json'])
    plan={'schema':scheduler.SCHEMA,'source_root':str(ROOT),'source_sha256':sources,'gpu_ids':list(gang.GPUS),
        'stages':stages,'protocol':{'schema':SCHEMA,'training':'hardCE + .001KL(policy||frozenSFT4375)',
            'epochs':4,'initialization':'SFT4375; fresh production optimizer, never smoke weights',
            'global_batch':48,'n_train_per_epoch':124316,'total_updates':10360,
            'ABC_schedule':trainer.SCHEDULE,'reference_policy':'SFT4375','only_training_target_changed':True,
            'gang_stages':'V2 CPU-supervised helpers; four shared GPU flocks acquired all-or-none, four idle/UUID probes, real4rank torchrun',
            'epoch_barriers':'clean trainer epoch checkpoint -> all52 inference shards -> all13 metric cohorts -> next epoch',
            'evaluation':'per epoch sevenOOD31695 plus3TIGER domains ×A/C ×validation/test full natural candidates',
            'n_inference_stages':208,'ood_rows_per_epoch':31695,'tiger_query_cohort_rows_per_epoch':62162,
            'selection':'all fixed four epoch endpoints; no test selection, no earlystop or test hyperparameter fitting',
            'resource_priority':'all existing primary/parent, source matched comparisons and generic reranker queues terminal before any CE gang smoke/train',
            'retained_checkpoint':'each exact2590-update epoch endpoint retained; Adam+4rank RNG resumed, epoch4 matched LR restart',
            'labels':'training has source-train only; inference uses label-free compiled arrays; scoring is separate CPU after sealed full predictions'}}
    scheduler.validate_plan(plan);return plan,jobs


def prepare(out=OUT,plan_path=PLAN):
    out,plan_path=Path(out).resolve(),Path(plan_path).resolve()
    require(out==OUT,'CE scientific namespace is fixed before training')
    receipt=read(out/'TRAINER_CPU_PREPARED.json');cfg=receipt['config']
    require(receipt['status']=='PASS' and cfg['out']==str(out/'train'),'Missing matched CPU trainer receipt')
    trainer.verify_run_identity(cfg);sources=source_pins();plan,jobs=build_plan(cfg,out,plan_path,sources)
    for name,job in jobs.items():locked_json(name,job)
    for stage in plan['stages']:
        if '--job' in stage['argv']:
            path=stage['argv'][stage['argv'].index('--job')+1]
            require(path in jobs,'Unregistered CE gang segment')
            stage['ready_files']=[pin(path)]
    locked_json(plan_path,plan)
    result={'schema':SCHEMA,'status':'PASS','plan_sha256':sha(plan_path),'n_stages':len(plan['stages']),
        'gpu_started':False,'source_sha256':sources,'job_sha256':{name:sha(name) for name in jobs}}
    locked_json(plan_path.with_suffix('.COMPLETE.json'),result);return result


def verify_core_terminal(out=OUT):
    """Schedule by honest terminal status only; never inspect metric scores."""
    out=Path(out).resolve();require(out==OUT,'Wrong CE scheduling-gate namespace')
    jobs=[];evidence={}
    for path,schema in CORE_MARKERS:
        marker=read(path);status=marker.get('status')
        require(marker.get('schema')==schema and status in ('PASS','PARTIAL','FAIL'),
            'Core queue has no explicit terminal producer marker: '+str(path))
        if schema==scheduler.STATE_SCHEMA:
            state=read(path.parent/'status.json')
            require(sha(path.parent/'status.json')==marker['status_sha256'] and
                state['plan_sha256']==marker['plan_sha256'] and state.get('stages') and
                all(value['status'] in ('PASS','FAIL') for value in state['stages'].values()),
                'Generic reranker controller still contains active/pending work')
            evidence[str(path.parent/'status.json')]=marker['status_sha256']
        else:
            require(isinstance(marker.get('files_sha256'),dict) and marker['files_sha256'],
                'Core report terminal marker has no sealed evidence')
            for name,expected in marker['files_sha256'].items():
                payload=(path.parent/name).resolve()
                require(payload.is_relative_to(path.parent) and sha(payload)==expected,'Changed terminal core payload')
                evidence[str(payload)]=expected
        evidence[str(path)]=sha(path)
        jobs.append({'path':str(path),'sha256':sha(path),'schema':schema,'status':status,
            'partial_or_failed_results_remain_na':status!='PASS',
            'interpretation':'terminal producer completion, not model quality or a test-score threshold'})
    payload={'schema':'matched_ce_core_priority_gate_v1','status':'PASS','core_jobs':jobs,
        'test_scores_inspected':False,'existing_plans_or_processes_modified':False,'evidence_sha256':evidence}
    directory=out/'core_terminal_gate';locked_json(directory/'terminal_jobs.json',payload)
    result={'schema':'matched_ce_core_priority_gate_v1','status':'PASS',
        'files_sha256':{'terminal_jobs.json':sha(directory/'terminal_jobs.json')},'evidence_sha256':evidence}
    locked_json(directory/'COMPLETE.json',result);return result


def finalize_report(out=OUT):
    """Execution PASS preserves a scientific PASS/PARTIAL report verbatim."""
    out=Path(out).resolve();require(out==OUT,'Wrong final CE report namespace')
    report=importlib.import_module('report_joint_ce_control');directory=out/'report'
    subprocess.run([str(PYTHON),'-B',str(ROOT/'scripts/baselines/report_joint_ce_control.py'),
        'build','--base',str(BASE),'--ce-root',str(out),'--out',str(directory),'--append'],
        cwd=ROOT,env=scheduler.task_environment(BASE,'cpu'),check=True)
    seal=read(directory/'COMPLETE.json')
    require(seal.get('status') in ('PASS','PARTIAL') and seal.get('appended_to_exp_res') is True and
        seal['recipe']['append_requested'] is True,'Final report is not a completed, safely appended scientific result')
    evidence={str(directory/'COMPLETE.json'):sha(directory/'COMPLETE.json')}
    for name,expected in seal['files_sha256'].items():
        path=(directory/name).resolve()
        require(path.is_relative_to(directory) and sha(path)==expected,'Final CE report payload changed')
        evidence[str(path)]=expected
    for name,expected in seal['evidence_sha256'].items():
        require(sha(name)==expected,'Final CE report producer evidence changed');evidence[name]=expected
    audit_path=directory/'append_transaction/audit.json';audit=read(audit_path)
    require(audit.get('status')=='PASS' and audit.get('anchor')==report.ANCHOR and
        seal['files_sha256'].get('append_transaction/audit.json')==sha(audit_path),
        'Final report has no valid safeappend PASS audit')
    payload={'schema':'matched_ce_final_report_execution_v1','status':'PASS',
        'scientific_report_status':seal['status'],'scientific_partial_status_preserved':True,
        'report_complete':pin(directory/'COMPLETE.json'),'safeappend_audit':pin(audit_path),
        'interpretation':'All planned CE computations and safeappend executed; unavailable historical references remain explicit NA, not synthetic successes.',
        'evidence_sha256':evidence}
    target=out/'final_report_execution';locked_json(target/'report_execution.json',payload)
    result={'schema':'matched_ce_final_report_execution_v1','status':'PASS','scientific_report_status':seal['status'],
        'files_sha256':{'report_execution.json':sha(target/'report_execution.json')},'evidence_sha256':evidence}
    locked_json(target/'COMPLETE.json',result);return result


def audit_ood_predictions(out,epoch,metrics,proof,evidence):
    """Do not infer CE identity merely from a scorer's correct denominator."""
    ce=importlib.import_module('ce_decider_adapter');compiled=BASE/'runs/native_ood_test'
    ready=read(compiled/'READY.json');root_sha=sha(compiled/'READY.json')
    require(ready['n_questions']==31695 and len(ready['shards'])==4,'Wrong OOD native cohort')
    expected_paths={}
    for index,assigned in enumerate(ready['shards']):
        directory=out/'ood'/f'epoch{epoch}'/f'shard{index}'
        cfg=read(directory/'run_config.json');seal=read(directory/'COMPLETE')
        model_path,adapter_path,measured_base,measured_adapter,reference=ce.checked_identity(
            proof['path'],epoch,cfg['base']['model_lock_path'])
        measured_model={'policy':f'matched_ce_same_kl_epoch{epoch}',
            'base_model_sha256':measured_base['files_sha256']['model.safetensors'],
            'adapter_sha256':proof['adapter_sha256']}
        require(cfg['schema']==ce.SCHEMA and cfg['policy']==f'matched_ce_same_kl_epoch{epoch}' and
            cfg['source_sha256']==ce.source_identity() and cfg['adapter']['path']==proof['path'] and
            cfg['adapter']['files_sha256']['adapter_model.safetensors']==proof['adapter_sha256'] and
            cfg['base']==measured_base and cfg['adapter']==measured_adapter and cfg['reference']==reference and
            cfg['model']==measured_model and cfg['compiled_root_ready']==ready and
            cfg['temperature']==1. and cfg['calibration']=='none' and cfg['production_result_eligible'] is True and
            cfg['input']['root_ready_sha256']==root_sha and cfg['input']['shard_index']==index and
            cfg['input']['root_complete_sha256']==sha(compiled/'COMPLETE.json') and
            cfg['input']['assigned_rows']==assigned['n_questions'] and cfg['test_labels_read'] is False,
            'OOD predictions do not belong to the exact fixed CE model/cohort')
        require(seal['status']=='PASS' and seal['n_rows']==assigned['n_questions'] and
            seal['n_failures']==0 and seal['production_result_eligible'] is True and
            set(seal['files_sha256'])=={'run_config.json','predictions.jsonl','loading_info.json','progress.json'} and
            seal['config_sha256']==scheduler.json_hash(cfg) and seal['test_labels_read'] is False,
            'Incomplete OOD CE shard')
        for name,expected in measured_base['files_sha256'].items():evidence[str(model_path/name)]=expected
        evidence[measured_base['model_lock_path']]=measured_base['model_lock_sha256']
        evidence[reference['control_protocol']]=reference['control_protocol_sha256']
        for name,expected in seal['files_sha256'].items():
            path=(directory/name).resolve();require(path.is_relative_to(directory) and sha(path)==expected,'Changed OOD CE prediction evidence')
            evidence[str(path)]=expected
        evidence[str(directory/'COMPLETE')]=sha(directory/'COMPLETE')
        expected_paths[str(directory/'predictions.jsonl')]=sha(directory/'predictions.jsonl')
    require(metrics['sources_sha256']['predictions']==expected_paths and
        metrics['sources_sha256']['inputs']==read(BASE/'runs/data/test/READY.json')['inputs']['sha256'],
        'OOD scorer used another prediction/input cohort')
    evidence[str(compiled/'READY.json')]=root_sha


def seal_epoch(out,plan_path,epoch):
    out,plan_path=Path(out).resolve(),Path(plan_path).resolve();plan=read(plan_path)
    require(out==OUT and epoch in (1,2,3,4),'Wrong fixed CE epoch/report scope')
    for name,expected in plan['source_sha256'].items():require(sha(name)==expected,'CE runtime source changed')
    checkpoint=out/'train/checkpoints'/f'step_{2590*epoch:08d}'
    proof=trainer.verify_ce_adapter(checkpoint,epoch=epoch,require_production=True)
    evidence={str(checkpoint/'COMPLETE'):proof['checkpoint_sha256'],str(plan_path):sha(plan_path)}
    ood_path=out/'ood'/f'epoch{epoch}'/'metrics.json';ood=read(ood_path)
    require(ood['status']=='PASS' and ood['n_questions']==31695 and
        {key:value['n_questions'] for key,value in ood['domains'].items()}==OOD_COUNTS,'Incomplete seven-domain CE results')
    audit_ood_predictions(out,epoch,ood,proof,evidence)
    evidence[str(ood_path)]=sha(ood_path);tiger=[]
    for domain in DOMAINS:
        for variant in ('A','C'):
            for split in ('validation','test'):
                directory=cohort_location(out,epoch,domain,variant,split)/'metrics'
                marker=read(directory/'COMPLETE');metrics=read(directory/'metrics.json')
                require(marker['status']=='PASS' and marker['metrics_sha256']==sha(directory/'metrics.json') and
                    metrics['status']=='PASS' and metrics['epoch']==epoch and metrics['domain']==domain and
                    metrics['variant']==variant and metrics['split']==split and metrics['n_questions']==COUNTS[domain][split],
                    'Incomplete/wrong-identity full TIGER CE metrics')
                for name,expected in marker['evidence_sha256'].items():require(sha(name)==expected,'Sealed TIGER CE evidence changed')
                evidence.update({str(directory/name):sha(directory/name) for name in ('COMPLETE','metrics.json')})
                tiger.append({'domain':domain,'variant':variant,'split':split,'n_questions':COUNTS[domain][split],
                    'metrics':pin(directory/'metrics.json'),'complete':pin(directory/'COMPLETE')})
    require(sum(row['n_questions'] for row in tiger)==62162,'TIGER query-cohort denominator differs')
    payload={'schema':'matched_ce_epoch_evaluation_index_v1','status':'PASS','epoch':epoch,
        'plan':pin(plan_path),'checkpoint':{'path':str(checkpoint),'complete_sha256':proof['checkpoint_sha256'],
            'adapter_sha256':proof['adapter_sha256'],'progress':proof['progress']},
        'ood':{'metrics':{**pin(ood_path),'n_questions':31695},'evaluation_root':str(out/'ood'/f'epoch{epoch}'),
            'compiled_root':str(BASE/'runs/native_ood_test')},'tiger':tiger,'source_sha256':plan['source_sha256']}
    directory=out/'epoch_evaluations'/f'epoch{epoch}';locked_json(directory/'metrics_index.json',payload)
    result={'schema':'matched_ce_epoch_evaluations_complete_v1','status':'PASS','epoch':epoch,
        'files_sha256':{'metrics_index.json':sha(directory/'metrics_index.json')},'evidence_sha256':evidence}
    locked_json(directory/'COMPLETE.json',result);return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for command in ('prepare','seal-epoch','verify-core','finalize-report'):
        q=sub.add_parser(command);q.add_argument('--out',default=str(OUT));q.add_argument('--plan',default=str(PLAN))
        if command=='seal-epoch':q.add_argument('--epoch',type=int,required=True,choices=(1,2,3,4))
    a=p.parse_args(argv)
    result=prepare(a.out,a.plan) if a.command=='prepare' else verify_core_terminal(a.out) if a.command=='verify-core' else finalize_report(a.out) if a.command=='finalize-report' else seal_epoch(a.out,a.plan,a.epoch)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
