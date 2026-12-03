#!/usr/bin/env python3
"""Deploy three-epoch rank-aware domain RL after the pending rank-hint comparison."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

import sidreasoner_reproduction_common as c

OUT=c.ROOT/'runs/sidreasoner_domain_rl_rank_3ep_20261016'
PREPARE_OUT=c.ROOT/'runs/sidreasoner_domain_rl_rank_3ep_20261016'
DATA=c.ROOT/'data/processed/sidreasoner_domain_rl_rank_3ep_20261016'
REMOTE_ROOT=Path('/data4/lyq/decider_tiger_rl')
STOP=False
SCRIPT_NAMES=(
    'scripts/run_sidreasoner_domain_rl_rank_queue.py','scripts/train_sidreasoner_domain_rl_rank.py',
    'scripts/evaluate_sidreasoner_domain_rl_rank.py','scripts/report_sidreasoner_domain_rl_rank.py',
    'scripts/evaluate_decider_benchmarks.py','scripts/evaluate_decider_amazon_natural_rerank_four_gpu.py',
    'scripts/evaluate_decider_amazon_natural_rerank.py',
    'scripts/sidreasoner_reproduction_common.py','scripts/amazon_rerank_campaign_common.py',
    'scripts/amazon_tiger_migrated_campaign_common.py','scripts/run_amazon_tiger_decider_rerank_migrated.py',
    'scripts/rank_sidreasoner_domain_rl_top14.py','scripts/train_tiger_sidreasoner.py',
    'scripts/rank_tiger_sidreasoner.py','scripts/prepare_tiger_sidreasoner.py',
    'scripts/build_decider_sidreasoner_cache.py',
)


def state(stage,**fields):
    c.atomic_json(OUT/'deployment_status.json',{'stage':stage,'time':c.now(),'pid':os.getpid(),**fields})


def guard():
    if STOP or (OUT/'deployment_control.json').exists():raise InterruptedError('Local deployment stopped')


def verify_runtime():
    ready=c.read(OUT/'runtime_ready.json')
    c.require(ready.get('status')=='PASS','Runtime was not sealed before deployment')
    c.verify_files({str(c.ROOT/relative_source_name(name)):sha for name,sha in ready['source_sha256'].items()})
    if ready.get('artifact_sha256'):c.verify_files(ready['artifact_sha256'])


def relative_source_name(name):
    path=Path(name)
    if not path.is_absolute():path=c.ROOT/path
    path=path.resolve()
    c.require(path.is_relative_to(c.ROOT.resolve()),'Runtime source escaped project root')
    return str(path.relative_to(c.ROOT.resolve()))


def mirrored_domain_evidence(remote_path,remote_out,mirror):
    path=Path(remote_path)
    if path.is_relative_to(remote_out):
        local=(mirror/path.relative_to(remote_out)).resolve()
        c.require(local.is_relative_to(mirror.resolve()),'Mirrored domain evidence escaped run')
        return local
    c.require(path==REMOTE_ROOT/'inputs/sft4375/COMPLETE','Unrecognized external domain evidence')
    from train_sidreasoner_domain_rl_rank import INIT_PINS
    local=c.SFT/'COMPLETE'
    c.require(c.digest(local)==INIT_PINS['COMPLETE'],'Original SFT4375 seal changed')
    return local


def pause(seconds):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        guard();time.sleep(min(2,end-time.monotonic()))


def run(command,*,stdin=None,allowed_codes=(0,)):
    guard()
    result=subprocess.run(list(map(str,command)),input=stdin,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    c.require(result.returncode in allowed_codes,'Command failed: '+shlex.join(list(map(str,command)))+'\n'+result.stderr[-4000:])
    return result.stdout


def ssh(args,command,*,stdin=None):
    return run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=20','-o','ControlPath='+args.control_path,
        args.host,shlex.join(list(map(str,command)))],stdin=stdin)


def rsync(args,source,target,*options,allow_vanished=False):
    transport=shlex.join(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=20','-o','ControlPath='+args.control_path])
    return run(['rsync','-aL','--partial','--partial-dir=.rsync-partial','--exclude=__pycache__',
        '--exclude=.*.tmp.*',*options,'-e',transport,source,target],allowed_codes=(0,24) if allow_vanished else (0,))


def configuration():
    remote=REMOTE_ROOT;out=remote/'runs/sidreasoner_domain_rl_rank_3ep_20261016'
    dataset=remote/'data/processed/sidreasoner_domain_rl_rank_3ep_20261016'
    queue={'schema':'sidreasoner_domain_rl_rank_queue_v5','out':str(out),
        'python':str(remote/'.venv-decider/bin/python'),'model':str(remote/'data/models/decider_2b_v8'),
        'model_lock':str(remote/'configs/decider_model_lock.json'),'init_adapter':str(remote/'inputs/sft4375'),
        'allowed_gpus':[0],'max_parallel':1,'poll_seconds':300,
        'micro_max_rows':24,'micro_max_tokens':49152,'domains':{},
        'evidence_files':[str(remote/name) for name in ('ENVIRONMENT_READY.json','FAST_KERNELS_READY.json','INPUTS_VERIFIED.json')]+[str(out/'INPUTS_VERIFIED.json')],
        'report':{'config':str(out/'report_config.json'),'out':str(out/'final_report')}}
    report={'schema':'sidreasoner_domain_rl_rank_report_config_v5',
        'bootstrap':{'resamples':2000,'seed':42},'domains':{}}
    weighting={'natural':1.0,'injected':0.1,'normalization':'sum_weights_per_global_optimizer_batch',
        'applies_to':['expected_reward_loss','ce','kl'],'assignment':'sealed_training_label_gt_injected'}
    for config in (queue,report):
        config['objective_revision']='rank_full_train_natural1_injected0p1_v1'
        config['sample_weighting']=dict(weighting)
    queue['evidence_files'].append(str(out/'weighting_policy.json'))
    for domain in c.DOMAINS:
        spec={'train':str(dataset/'train'/domain),
            'validation':{'data':str(remote/'data/processed/sidreasoner_rank_hint_20261016/validation'/domain),'labels':str(remote/'data/processed/sidreasoner_domain_rl_var_k_20261016/labels/validation'/domain)},
            'test':{'data':str(remote/'data/processed/sidreasoner_rank_hint_20261016/test'/domain),'labels':str(remote/'inputs/natural_test_labels'/domain)}}
        queue['domains'][domain]=spec
        report['domains'][domain]={'train_data':spec['train'],
            'labels':{split:spec[split]['labels'] for split in ('validation','test')},
            'evaluations':{epoch:{split:str(out/'eval'/domain/epoch/split) for split in ('validation','test')}
                for epoch in ('epoch0','epoch1','epoch2','epoch3')}}
    return queue,report


def verify_deployed_inputs(args):
    """Verify only new artifacts, without replacing old queue evidence."""
    import json
    files={}
    for directory in (DATA,c.ROOT/'data/processed/sidreasoner_rank_hint_20261016'):
        for parent,dirs,names in os.walk(directory,followlinks=True):
            dirs[:]=[name for name in dirs if name!='__pycache__']
            for name in names:
                path=Path(parent)/name
                if path.suffix=='.pyc':continue
                files[str(path.relative_to(c.ROOT))]={'bytes':path.stat().st_size,'sha256':c.digest(path)}
    for name,sha in c.read(OUT/'runtime_ready.json')['source_sha256'].items():
        relative=relative_source_name(name)
        path=c.ROOT/relative
        files[relative]={'bytes':path.stat().st_size,'sha256':sha}
    for name in ('queue_config.json','report_config.json','weighting_policy.json','TRAIN_PREPARED.json',
                 'candidate_rank_label_audit_detailed.json','natural_rank_hint_eval_audit.json','deployment_data_dependencies.json'):
        path=OUT/name
        files[str(path.relative_to(c.ROOT))]={'bytes':path.stat().st_size,'sha256':c.digest(path)}
    manifest={'root':str(REMOTE_ROOT),'files':files}
    c.atomic_json(OUT/'input_manifest.json',manifest)
    code='''import hashlib,json,os,sys
from pathlib import Path
m=json.load(sys.stdin);root=Path(m['root']).resolve();total=0
for name,entry in m['files'].items():
 p=(root/name).resolve();assert p.is_relative_to(root) and p.is_file(),name
 assert p.stat().st_size==entry['bytes'],name
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 assert h.hexdigest()==entry['sha256'],name
 total+=entry['bytes']
r={'status':'PASS','files':len(m['files']),'bytes':total,'root':str(root)}
p=root/'runs/sidreasoner_domain_rl_rank_3ep_20261016/INPUTS_VERIFIED.json';t=p.with_suffix('.tmp')
t.write_text(json.dumps(r,sort_keys=True,indent=2));os.replace(t,p)
print(json.dumps(r))
'''
    proof=json.loads(ssh(args,['python3','-c',code],stdin=json.dumps(manifest)))
    c.require(proof['status']=='PASS','New rank-aware inputs did not verify')
    c.atomic_json(OUT/'inputs_verified.json',proof)


def wait_for_prior_evaluation():
    state('waiting_for_rank_hint_evaluation_and_original_resume',gpu_started=False)
    prior=c.ROOT/'runs/sidreasoner_rank_hint_20261016'
    while not (prior/'COMPLETE').exists():
        guard();pause(15)
    done=c.read(prior/'COMPLETE')
    c.require(done.get('evaluation_succeeded') is True and done.get('training_resumed') is True,
        'Previous rank-hint evaluation did not finish and restore its original training')
    for name,sha in done['files_sha256'].items():
        path=(prior/name).resolve()
        c.require(path.is_relative_to(prior.resolve()) and c.digest(path)==sha,'Prior campaign completion evidence changed')
    proof=c.read(prior/'remote/TRAINING_RESUMED.json')
    c.require(proof.get('status')=='PASS' and proof.get('observed_train_update',{}).get('update',-1)>1017,
        'Original Games training restoration was not verified by a new update')
    paused=c.read(prior/'remote/paused_state_proof.json')
    c.require(all(proof.get(key)==paused.get(key) for key in ('optimizer_sha256','scheduler_sha256','rng_sha256')),
        'Original Games optimizer/scheduler/RNG restoration did not match the paused state')
    c.atomic_json(OUT/'previous_evaluation_complete.json',{'status':'PASS','time':c.now(),
        'completion_sha256':c.digest(prior/'COMPLETE'),'resume_proof_sha256':c.digest(prior/'remote/TRAINING_RESUMED.json')})


def handoff_old_queue(args):
    import json,signal
    from run_amazon_tiger_decider_rerank_migrated import same_process
    old=c.ROOT/'runs/sidreasoner_domain_rl_var_k_20261016'
    launch=c.read(old/'deployment_launch.json')['process_identity']
    if not (OUT/'old_queue_handoff.json').exists():
        c.atomic_json(old/'deployment_control.json',{'stop':True,'time':c.now(),
            'reason':'user_requested_rank_aware_three_epoch_restart'})
        if same_process(launch):os.kill(launch['pid'],signal.SIGTERM)
        while same_process(launch):
            state('waiting_for_old_local_mirror_exit',gpu_started=False);pause(2)
    code='''import hashlib,json,os,sys
from pathlib import Path
from datetime import datetime
root=Path('/data4/lyq/decider_tiger_rl');out=root/'runs/sidreasoner_domain_rl_var_k_20261016'
sys.path.insert(0,str(root/'scripts'))
from run_sidreasoner_domain_rl_var_k_queue import atomic,same_process
s=json.loads((out/'status.json').read_text());assert s['machine']['root']==str(root) and s['machine']['uid']==os.getuid()
control=out/'control.json';reason='user_requested_rank_aware_three_epoch_restart'
if s['state'] not in ('complete','stopped'):
 if control.exists():assert json.loads(control.read_text()).get('reason')==reason
 else:atomic(control,{'stop':True,'reason':reason,'time':datetime.now().astimezone().isoformat()})
live=[]
for f in (out/'processes').glob('*.json'):
 r=json.loads(f.read_text())
 if r.get('identity') and same_process(r['identity']):live.append(r['identity']['pid'])
ready=s['state'] in ('stopped','complete') and not live
r={'status':'PASS' if ready else 'WAITING','time':datetime.now().astimezone().isoformat(),'queue_status':s,'live_owned_children':live}
if ready:
 cps={}
 for domain in ('amazon_industrial','amazon_games','amazon_office'):
  f=out/'rl'/domain/'latest_checkpoint.txt'
  if f.exists():
   cp=Path(f.read_text().strip());seal=json.loads((cp/'COMPLETE').read_text())
   for name,sha in seal['files_sha256'].items():assert hashlib.sha256((cp/name).read_bytes()).hexdigest()==sha
   cps[domain]={'path':str(cp),'progress':json.loads((cp/'progress.json').read_text()),'complete_sha256':hashlib.sha256((cp/'COMPLETE').read_bytes()).hexdigest()}
 r['preserved_checkpoints']=cps
print(json.dumps(r))
'''
    while True:
        receipt=json.loads(ssh(args,[REMOTE_ROOT/'.venv-decider/bin/python','-B','-c',code]))
        c.atomic_json(OUT/'old_queue_handoff_status.json',receipt)
        if receipt['status']=='PASS':
            rsync(args,args.host+':'+str(REMOTE_ROOT/'runs/sidreasoner_domain_rl_var_k_20261016')+'/',
                str(old/'remote')+'/',allow_vanished=False)
            for checkpoint in receipt['preserved_checkpoints'].values():
                remote_cp=Path(checkpoint['path'])
                local_cp=old/'remote'/remote_cp.relative_to(REMOTE_ROOT/'runs/sidreasoner_domain_rl_var_k_20261016')
                c.require(c.digest(local_cp/'COMPLETE')==checkpoint['complete_sha256'],'Final old checkpoint mirror seal changed')
                for name,sha in c.read(local_cp/'COMPLETE')['files_sha256'].items():
                    c.require(c.digest(local_cp/name)==sha,'Final old checkpoint mirror contents changed')
            c.atomic_json(OUT/'old_queue_handoff.json',receipt);return
        state('waiting_for_old_queue_checkpoint',gpu_started=False);pause(5)


def deploy(args):
    verify_runtime()
    state('waiting_for_rank_training_data',gpu_started=False)
    while not (OUT/'TRAIN_PREPARED.json').exists():
        if (OUT/'prepare_status.json').exists():
            current=c.read(OUT/'prepare_status.json')
            c.require(current.get('state') not in ('failed','stopped'),'Rank-aware data preparation stopped')
        pause(10)
    c.require(c.read(OUT/'TRAIN_PREPARED.json').get('status')=='PASS','Rank-aware training data is incomplete')
    hint=c.ROOT/'data/processed/sidreasoner_rank_hint_20261016'
    for domain in c.DOMAINS:
        for split in ('validation','test'):
            while not (hint/split/domain/'COMPLETE').exists():pause(5)
    state('syncing_rank_training_inputs',gpu_started=False)
    names=[relative_source_name(name) for name in c.read(OUT/'runtime_ready.json')['source_sha256']]
    source_list=OUT/'runtime_sync_files.txt';source_list.write_text('\n'.join(names)+'\n')
    rsync(args,str(c.ROOT)+'/',args.host+':'+str(REMOTE_ROOT)+'/', '--files-from='+str(source_list))
    rsync(args,str(DATA)+'/',args.host+':'+str(REMOTE_ROOT/'data/processed/sidreasoner_domain_rl_rank_3ep_20261016')+'/', '--mkpath')
    rsync(args,str(hint)+'/',args.host+':'+str(REMOTE_ROOT/'data/processed/sidreasoner_rank_hint_20261016')+'/', '--mkpath')
    remote_out=REMOTE_ROOT/'runs/sidreasoner_domain_rl_rank_3ep_20261016'
    ssh(args,['mkdir','-p',remote_out])
    queue,report=configuration()
    for name,value in (('queue_config.json',queue),('report_config.json',report)):
        local=OUT/name
        if local.exists():c.require(c.read(local)==value,'Frozen rank-aware deployment config changed')
        else:c.atomic_json(local,value)
        rsync(args,str(local),args.host+':'+str(remote_out/name))
    policy=OUT/'weighting_policy.json'
    c.require(c.read(policy).get('status')=='PASS','Weighted sample policy is not sealed')
    for name in ('weighting_policy.json','TRAIN_PREPARED.json','candidate_rank_label_audit_detailed.json',
                 'natural_rank_hint_eval_audit.json','deployment_data_dependencies.json'):
        rsync(args,str(OUT/name),args.host+':'+str(remote_out/name))
    verify_deployed_inputs(args)
    verify_runtime()
    state('remote_rank_training_cpu_preflight',gpu_started=False)
    ssh(args,[REMOTE_ROOT/'.venv-decider/bin/python','-B',REMOTE_ROOT/'scripts/run_sidreasoner_domain_rl_rank_queue.py',
        '--config',remote_out/'queue_config.json','--prepare-only'])
    wait_for_prior_evaluation()
    state('handing_over_from_rank_free_training',gpu_started=False)
    handoff_old_queue(args)
    launcher='''from pathlib import Path
import json,os,subprocess,sys
root=Path(sys.argv[1]);out=root/'runs/sidreasoner_domain_rl_rank_3ep_20261016'
sys.path[:0]=[str(root/'scripts')]
from run_amazon_tiger_decider_rerank_migrated import bind_child_identity,same_process
from amazon_rerank_campaign_common import atomic_json
path=out/'controller_launch.json'
if path.exists() and same_process(json.loads(path.read_text())['process_identity']):
 print(json.dumps(json.loads(path.read_text())));raise SystemExit
script=root/'scripts/run_sidreasoner_domain_rl_rank_queue.py'
cmd=[str(root/'.venv-decider/bin/python'),'-B',str(script),'--config',str(out/'queue_config.json')]
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONPATH=str(root/'src')+':'+str(root/'vendor/decider'))
with (out/'controller.log').open('a',buffering=1) as log:
 p=subprocess.Popen(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
identity=bind_child_identity(p,cmd,script)
assert identity
record={'command':cmd,'process_identity':identity};atomic_json(path,record);print(json.dumps(record))
'''
    identity=json.loads(ssh(args,[REMOTE_ROOT/'.venv-decider/bin/python','-B','-c',launcher,REMOTE_ROOT]))
    c.atomic_json(OUT/'remote_controller_launch.json',identity)
    return remote_out


def monitor(args,remote_out):
    import json
    while True:
        code='from pathlib import Path; import json; p=Path('+repr(str(remote_out))+'); print(json.dumps({"complete":(p/"COMPLETE").exists(),"status":json.loads((p/"status.json").read_text()) if (p/"status.json").exists() else {"state":"starting"}}))'
        snapshot=json.loads(ssh(args,[REMOTE_ROOT/'.venv-decider/bin/python','-B','-c',code]))
        c.atomic_json(OUT/'remote_status_snapshot.json',snapshot)
        rsync(args,args.host+':'+str(remote_out)+'/',str(OUT/'remote')+'/',allow_vanished=not snapshot['complete'])
        status=snapshot['status'];stage=status.get('state',status.get('stage','unknown'))
        state('remote_'+stage,remote_status=status)
        c.require(stage not in ('failed','stopped'),'Remote run stopped: '+str(status))
        if snapshot['complete']:break
        pause(300)
    mirror=(OUT/'remote').resolve();global_marker=c.read(mirror/'COMPLETE')
    c.require(global_marker['status']=='PASS','Mirrored run is incomplete')
    for name,sha in global_marker['files_sha256'].items():
        path=(mirror/name).resolve()
        c.require(path.is_relative_to(mirror) and c.digest(path)==sha,'Mirrored run evidence changed')
    for domain in c.DOMAINS:
        done=c.read(mirror/'domains'/domain/'COMPLETE')
        c.require(done['status']=='PASS' and done['domain']==domain and done['epochs']==3,'Wrong domain completion')
        for remote_path,sha in done['evidence_sha256'].items():
            path=mirrored_domain_evidence(remote_path,remote_out,mirror)
            c.require(c.digest(path)==sha,'Mirrored domain evidence changed')
    directory=mirror/'final_report';marker=c.read(directory/'COMPLETE')
    c.require(marker['status']=='PASS','Mirrored report is incomplete')
    for name,sha in marker['files_sha256'].items():
        path=(directory/name).resolve();c.require(path.is_relative_to(directory.resolve()) and c.digest(path)==sha,'Mirrored report bytes changed')
    from append_mixed_experiment_report import append_immutable_report
    proof=append_immutable_report(directory/'report.md','sidreasoner-domain-rl-rank-3ep-20261016',
        'SIDReasoner 三域分别排名感知 RL：随机K8～14，0.8期望＋0.2CE＋0.001KL、各3epoch',
        {str(path):c.digest(path) for path in (directory/'COMPLETE',OUT/'remote/COMPLETE',OUT/'queue_config.json',OUT/'remote_status_snapshot.json')},
        OUT/'report_append',root=c.ROOT)
    c.require(proof['status']=='PASS','Canonical report append failed')
    c.atomic_json(OUT/'COMPLETE',{'status':'PASS','time':c.now(),'remote_host':args.host,
        'files_sha256':{str(path.relative_to(OUT)):c.digest(path) for path in
            (OUT/'remote/COMPLETE',directory/'COMPLETE',OUT/'report_append/audit.json')}})
    state('complete',report=str(directory/'report.md'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',default='lyq@10.249.40.204');parser.add_argument('--control-path',required=True)
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'deployment.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def stop(*_):
            global STOP
            STOP=True
        signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
        try:
            remote_out=deploy(args);monitor(args,remote_out)
        except BaseException as error:
            state('stopped' if isinstance(error,InterruptedError) else 'failed',error=repr(error));raise


if __name__=='__main__':main()
