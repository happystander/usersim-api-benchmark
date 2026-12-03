#!/usr/bin/env python3
"""Deploy variable-K domain RL, retaining all previous fixed-K experiments."""
from __future__ import annotations
import argparse
import fcntl
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

import sidreasoner_reproduction_common as c

OUT=c.ROOT/'runs/sidreasoner_domain_rl_var_k_20261016'
PREPARE_OUT=c.ROOT/'runs/sidreasoner_domain_rl_var_k_20261016'
DATA=c.ROOT/'data/processed/sidreasoner_domain_rl_var_k_20261016'
REMOTE_ROOT=Path('/data4/lyq/decider_tiger_rl')
STOP=False
SCRIPT_NAMES=(
    'scripts/run_sidreasoner_domain_rl_var_k_queue.py','scripts/train_sidreasoner_domain_rl_var_k.py',
    'scripts/evaluate_sidreasoner_domain_rl_var_k.py','scripts/report_sidreasoner_domain_rl_var_k.py',
    'scripts/evaluate_decider_benchmarks.py','scripts/evaluate_decider_amazon_natural_rerank_four_gpu.py',
    'scripts/evaluate_decider_amazon_natural_rerank.py',
    'scripts/sidreasoner_reproduction_common.py','scripts/amazon_rerank_campaign_common.py',
    'scripts/amazon_tiger_migrated_campaign_common.py','scripts/run_amazon_tiger_decider_rerank_migrated.py',
    'scripts/rank_sidreasoner_domain_rl_top14.py','scripts/train_tiger_sidreasoner.py',
    'scripts/rank_tiger_sidreasoner.py','scripts/prepare_tiger_sidreasoner.py',
    'scripts/build_sidreasoner_domain_rl_var_k_cache.py','scripts/build_decider_sidreasoner_cache.py',
)


def state(stage,**fields):
    c.atomic_json(OUT/'deployment_status.json',{'stage':stage,'time':c.now(),'pid':os.getpid(),**fields})


def guard():
    if STOP or (OUT/'deployment_control.json').exists():raise InterruptedError('Local deployment stopped')


def verify_runtime():
    ready=c.read(OUT/'runtime_ready.json')
    c.require(ready.get('status')=='PASS','Runtime was not sealed before deployment')
    c.verify_files(ready['source_sha256'])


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
    remote=REMOTE_ROOT;out=remote/'runs/sidreasoner_domain_rl_var_k_20261016'
    dataset=remote/'data/processed/sidreasoner_domain_rl_var_k_20261016'
    queue={'schema':'sidreasoner_domain_rl_var_k_queue_v4','out':str(out),
        'python':str(remote/'.venv-decider/bin/python'),'model':str(remote/'data/models/decider_2b_v8'),
        'model_lock':str(remote/'configs/decider_model_lock.json'),'init_adapter':str(remote/'inputs/sft4375'),
        'allowed_gpus':[0],'max_parallel':1,'poll_seconds':300,
        'micro_max_rows':24,'micro_max_tokens':49152,'domains':{},
        'evidence_files':[str(remote/name) for name in ('ENVIRONMENT_READY.json','FAST_KERNELS_READY.json','INPUTS_VERIFIED.json')],
        'report':{'config':str(out/'report_config.json'),'out':str(out/'final_report')}}
    report={'schema':'sidreasoner_domain_rl_var_k_report_config_v4','baseline':str(remote/'inputs/baseline'),
        'baseline_complete_sha256':c.digest(c.OUT/'final_report/COMPLETE'),
        'bootstrap':{'resamples':2000,'seed':42},'domains':{}}
    for domain in c.DOMAINS:
        spec={'train':str(dataset/'train'/domain),
            'validation':{'data':str(dataset/'validation'/domain),'labels':str(dataset/'labels/validation'/domain)},
            'test':{'data':str(remote/'inputs/natural_test'/domain),'labels':str(remote/'inputs/natural_test_labels'/domain)}}
        queue['domains'][domain]=spec
        report['domains'][domain]={'train_data':spec['train'],
            'labels':{split:spec[split]['labels'] for split in ('validation','test')},
            'evaluations':{epoch:{split:str(out/'eval'/domain/epoch/split) for split in ('validation','test')}
                for epoch in ('epoch1','epoch2')}}
    return queue,report


def verify_deployed_inputs(args,bundle):
    """Recheck this host's bytes; never reuse another server's receipt."""
    import json
    files={}
    for directory,dirs,names in os.walk(bundle,followlinks=True):
        dirs[:]=[name for name in dirs if name!='__pycache__']
        for name in names:
            path=Path(directory)/name
            if path.suffix=='.pyc':continue
            relative=str(path.relative_to(bundle))
            files[relative]={'bytes':path.stat().st_size,'sha256':c.digest(path)}
    for name in SCRIPT_NAMES:
        path=c.ROOT/name
        files[name]={'bytes':path.stat().st_size,'sha256':c.digest(path)}
    manifest={'schema':'sidreasoner_a800_deployed_inputs_v1','host':args.host,
        'root':str(REMOTE_ROOT),'files':files}
    c.atomic_json(OUT/'a800_input_manifest.json',manifest)
    code='''import hashlib,json,os,sys
from pathlib import Path
from datetime import datetime,timezone
m=json.load(sys.stdin);root=Path(m['root']).resolve();total=0
for name,entry in m['files'].items():
 p=(root/name).resolve()
 assert p.is_relative_to(root) and p.is_file(),name
 assert p.stat().st_size==entry['bytes'],name
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 assert h.hexdigest()==entry['sha256'],name
 total+=entry['bytes']
manifest=root/'INPUT_MANIFEST.json';tmp=manifest.with_suffix('.tmp')
tmp.write_text(json.dumps(m,sort_keys=True,indent=2)+'\\n');os.replace(tmp,manifest)
r={'status':'PASS','time':datetime.now(timezone.utc).isoformat(),'host':m['host'],
 'root':str(root),'files':len(m['files']),'bytes':total,
 'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest()}
p=root/'INPUTS_VERIFIED.json';tmp=p.with_suffix('.tmp')
tmp.write_text(json.dumps(r,sort_keys=True,indent=2)+'\\n');os.replace(tmp,p)
print(json.dumps(r))
'''
    receipt=json.loads(ssh(args,['python3','-c',code],stdin=json.dumps(manifest)))
    c.require(receipt['status']=='PASS' and receipt['root']==str(REMOTE_ROOT),'A800 input verification failed')
    c.atomic_json(OUT/'a800_inputs_verified.json',receipt)


def deploy(args):
    verify_runtime()
    state('waiting_for_cpu_data',gpu_started=False)
    while not (PREPARE_OUT/'PREPARED').exists():
        if (PREPARE_OUT/'prepare_status.json').exists():
            status=c.read(PREPARE_OUT/'prepare_status.json')
            c.require(status['state'] not in ('failed','stopped'),'CPU preparation did not complete: '+str(status))
        pause(15)
    ready=c.read(PREPARE_OUT/'PREPARED');c.require(ready['status']=='PASS','CPU preparation failed')
    prep=c.read(PREPARE_OUT/'prepare_plan.json');c.verify_files(prep['source_sha256'])
    state('syncing_inputs',gpu_started=False)
    bundle=c.ROOT/'results/sidreasoner_domain_rl_20261016/transfer_bundle'
    rsync(args,str(bundle)+'/',args.host+':'+str(REMOTE_ROOT)+'/')
    names=list(SCRIPT_NAMES)
    for name in names:c.require((c.ROOT/name).is_file(),'Missing final runtime source: '+name)
    source_list=OUT/'runtime_sync_files.txt';source_list.write_text('\n'.join(names)+'\n')
    rsync(args,str(c.ROOT)+'/',args.host+':'+str(REMOTE_ROOT)+'/', '--files-from='+str(source_list))
    rsync(args,str(DATA)+'/',args.host+':'+str(REMOTE_ROOT/'data/processed/sidreasoner_domain_rl_var_k_20261016')+'/', '--mkpath')
    # Preserve the natural-pool evidence and preparation receipts on the execution host.
    rsync(args,str(PREPARE_OUT/'ranked')+'/',args.host+':'+str(REMOTE_ROOT/'runs/sidreasoner_domain_rl_var_k_20261016/inputs_prepare/ranked')+'/', '--mkpath')
    remote_out=REMOTE_ROOT/'runs/sidreasoner_domain_rl_var_k_20261016'
    queue,report=configuration()
    for name,value in (('queue_config.json',queue),('report_config.json',report)):
        local=OUT/name
        if local.exists():c.require(c.read(local)==value,'Frozen deployment configuration changed')
        else:c.atomic_json(local,value)
    rsync(args,str(OUT/'queue_config.json'),args.host+':'+str(remote_out/'queue_config.json'))
    rsync(args,str(OUT/'report_config.json'),args.host+':'+str(remote_out/'report_config.json'))
    state('verifying_a800_inputs',gpu_started=False)
    verify_deployed_inputs(args,bundle)
    env_ready=REMOTE_ROOT/'ENVIRONMENT_READY.json'
    code='from pathlib import Path; import json; p=Path('+repr(str(env_ready))+'); k=p.parent/"FAST_KERNELS_READY.json"; v=p.parent/"INPUTS_VERIFIED.json"; print(json.dumps({"ready":p.is_file() and k.is_file() and v.is_file(),"receipt":json.loads(p.read_text()) if p.is_file() else None,"fast_kernels":json.loads(k.read_text()) if k.is_file() else None,"static_inputs_verified":json.loads(v.read_text()).get("status")=="PASS" if v.is_file() else False}))'
    import json
    while True:
        evidence=json.loads(ssh(args,[REMOTE_ROOT/'.venv-decider/bin/python','-B','-c',code]))
        if evidence['ready']:break
        state('waiting_for_remote_environment',gpu_started=False);pause(30)
    c.atomic_json(OUT/'deployed_environment.json',evidence)
    verify_runtime()
    state('remote_cpu_preflight',gpu_started=False)
    ssh(args,[REMOTE_ROOT/'.venv-decider/bin/python','-B',REMOTE_ROOT/'scripts/run_sidreasoner_domain_rl_var_k_queue.py',
        '--config',remote_out/'queue_config.json','--prepare-only'])
    launcher='''from pathlib import Path
import json,os,subprocess,sys
root=Path(sys.argv[1]);out=root/'runs/sidreasoner_domain_rl_var_k_20261016'
sys.path[:0]=[str(root/'scripts')]
from run_amazon_tiger_decider_rerank_migrated import bind_child_identity,same_process
from amazon_rerank_campaign_common import atomic_json
path=out/'controller_launch.json'
if path.exists() and same_process(json.loads(path.read_text())['process_identity']):
 print(json.dumps(json.loads(path.read_text())));raise SystemExit
script=root/'scripts/run_sidreasoner_domain_rl_var_k_queue.py'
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
        c.require(done['status']=='PASS' and done['domain']==domain and done['epochs']==2,'Wrong domain completion')
        for remote_path,sha in done['evidence_sha256'].items():
            path=Path(remote_path)
            c.require(path.is_relative_to(remote_out),'Domain evidence escaped remote run')
            c.require(c.digest(mirror/path.relative_to(remote_out))==sha,'Mirrored domain evidence changed')
    directory=mirror/'final_report';marker=c.read(directory/'COMPLETE')
    c.require(marker['status']=='PASS','Mirrored report is incomplete')
    for name,sha in marker['files_sha256'].items():
        path=(directory/name).resolve();c.require(path.is_relative_to(directory.resolve()) and c.digest(path)==sha,'Mirrored report bytes changed')
    from append_mixed_experiment_report import append_immutable_report
    proof=append_immutable_report(directory/'report.md','sidreasoner-domain-rl-var-k-20261016',
        'SIDReasoner 三域分别 RL：随机K8～14，0.8期望＋0.2CE＋0.001KL、各2epoch',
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
