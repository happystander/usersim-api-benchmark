#!/usr/bin/env python3
"""Deploy independently initialized A/B/C rank-hint curriculum RL on A800 GPU 0."""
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

OUT=c.ROOT/'runs/sidreasoner_domain_rl_rank_curriculum_20261018'
DATA=c.ROOT/'data/processed/sidreasoner_domain_rl_rank_curriculum_20261018'
REMOTE_ROOT=Path('/data4/lyq/decider_tiger_rl')
STOP=False
ARTIFACT_NAMES=('weighting_policy.json','TRAIN_PREPARED.json')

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
    from train_sidreasoner_domain_rl_rank_curriculum import INIT_PINS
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
    remote=REMOTE_ROOT;out=remote/'runs/sidreasoner_domain_rl_rank_curriculum_20261018'
    dataset=remote/'data/processed/sidreasoner_domain_rl_rank_curriculum_20261018'
    queue={'schema':'sidreasoner_domain_rl_rank_curriculum_queue_v6','out':str(out),
        'python':str(remote/'.venv-decider/bin/python'),'model':str(remote/'data/models/decider_2b_v8'),
        'model_lock':str(remote/'configs/decider_model_lock.json'),'init_adapter':str(remote/'inputs/sft4375'),
        'allowed_gpus':[0],'max_parallel':1,'poll_seconds':300,
        'micro_max_rows':24,'micro_max_tokens':49152,'domains':{},
        'evidence_files':[str(remote/name) for name in ('ENVIRONMENT_READY.json','FAST_KERNELS_READY.json','INPUTS_VERIFIED.json')]+[str(out/'INPUTS_VERIFIED.json')],
        'report':{'config':str(out/'report_config.json'),'out':str(out/'final_report')}}
    report={'schema':'sidreasoner_domain_rl_rank_curriculum_report_config_v6',
        'bootstrap':{'resamples':2000,'seed':42},'domains':{}}
    weighting={'natural':1.0,'injected':0.1,'normalization':'sum_weights_per_global_optimizer_batch',
        'applies_to':['expected_reward_loss','ce','kl'],'assignment':'sealed_training_label_gt_injected'}
    for config in (queue,report):
        config['objective_revision']='rank_full_train_natural1_injected0p1_v1'
        config['sample_weighting']=dict(weighting)
        config['curriculum_revision']='rank_hint_abc_curriculum_v1'
        config['curriculum_schedule']={
            '1':{'A':0.8,'B':0.1,'C':0.1},
            '2':{'A':0.4,'B':0.3,'C':0.3},
            '3':{'A':0.0,'B':0.3,'C':0.7}}
        config['partial_rank_keep_probability']=0.5
        config['primary_evaluation_variant']='C'
    queue['evidence_files'].append(str(out/'weighting_policy.json'))
    queue['evidence_files'].append(str(out/'TRAIN_PREPARED.json'))
    for domain in c.DOMAINS:
        spec={'train':str(dataset/'train'/domain)}
        for split in ('validation','test'):
            labels=(remote/'data/processed/sidreasoner_domain_rl_var_k_20261016/labels/validation'/domain
                    if split=='validation' else remote/'inputs/natural_test_labels'/domain)
            spec[split]={'labels':str(labels),
                'variants':{variant:str(dataset/'eval'/variant/split/domain) for variant in ('A','B','C')}}
        queue['domains'][domain]=spec
        report['domains'][domain]={'train_data':spec['train'],
            'labels':{split:spec[split]['labels'] for split in ('validation','test')},
            'evaluations':{variant:{epoch:{split:str(out/'eval'/domain/variant/epoch/split)
                for split in ('validation','test')} for epoch in ('epoch0','epoch1','epoch2','epoch3')}
                for variant in ('A','B','C')}}
    return queue,report


def preflight_command(remote_out):
    return ['env','CUDA_VISIBLE_DEVICES=','PYTHONDONTWRITEBYTECODE=1',
        'OMP_NUM_THREADS=2','OPENBLAS_NUM_THREADS=2','MKL_NUM_THREADS=2',
        'PYTHONPATH='+':'.join(str(REMOTE_ROOT/name) for name in ('src','vendor/decider','scripts')),
        REMOTE_ROOT/'.venv-decider/bin/python','-B',
        REMOTE_ROOT/'scripts/run_sidreasoner_domain_rl_rank_curriculum_queue.py',
        '--config',remote_out/'queue_config.json','--prepare-only']


def verify_deployed_inputs(args):
    """Verify only new artifacts, without replacing old queue evidence."""
    import json
    files={}
    for directory in (DATA,):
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
    for name in ('queue_config.json','report_config.json',*ARTIFACT_NAMES):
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
p=root/'runs/sidreasoner_domain_rl_rank_curriculum_20261018/INPUTS_VERIFIED.json';t=p.with_suffix('.tmp')
t.write_text(json.dumps(r,sort_keys=True,indent=2));os.replace(t,p)
print(json.dumps(r))
'''
    proof=json.loads(ssh(args,['python3','-c',code],stdin=json.dumps(manifest)))
    c.require(proof['status']=='PASS','New rank-aware inputs did not verify')
    c.atomic_json(OUT/'inputs_verified.json',proof)


def deploy(args):
    verify_runtime()
    state('waiting_for_rank_training_data',gpu_started=False)
    while not (OUT/'TRAIN_PREPARED.json').exists():
        if (OUT/'prepare_status.json').exists():
            current=c.read(OUT/'prepare_status.json')
            c.require(current.get('state') not in ('failed','stopped'),'Rank-aware data preparation stopped')
        pause(10)
    c.require(c.read(OUT/'TRAIN_PREPARED.json').get('status')=='PASS','Rank-aware training data is incomplete')
    state('syncing_rank_training_inputs',gpu_started=False)
    names=[relative_source_name(name) for name in c.read(OUT/'runtime_ready.json')['source_sha256']]
    source_list=OUT/'runtime_sync_files.txt';source_list.write_text('\n'.join(names)+'\n')
    rsync(args,str(c.ROOT)+'/',args.host+':'+str(REMOTE_ROOT)+'/', '--files-from='+str(source_list))
    rsync(args,str(DATA)+'/',args.host+':'+str(REMOTE_ROOT/'data/processed/sidreasoner_domain_rl_rank_curriculum_20261018')+'/', '--mkpath')
    remote_out=REMOTE_ROOT/'runs/sidreasoner_domain_rl_rank_curriculum_20261018'
    ssh(args,['mkdir','-p',remote_out])
    queue,report=configuration()
    for name,value in (('queue_config.json',queue),('report_config.json',report)):
        local=OUT/name
        if local.exists():c.require(c.read(local)==value,'Frozen rank-aware deployment config changed')
        else:c.atomic_json(local,value)
        rsync(args,str(local),args.host+':'+str(remote_out/name))
    policy=OUT/'weighting_policy.json'
    c.require(c.read(policy).get('status')=='PASS','Weighted sample policy is not sealed')
    for name in ARTIFACT_NAMES:
        rsync(args,str(OUT/name),args.host+':'+str(remote_out/name))
    verify_deployed_inputs(args)
    verify_runtime()
    state('remote_rank_training_cpu_preflight',gpu_started=False)
    ssh(args,preflight_command(remote_out))
    launcher='''from pathlib import Path
import json,os,subprocess,sys
root=Path(sys.argv[1]);out=root/'runs/sidreasoner_domain_rl_rank_curriculum_20261018'
sys.path[:0]=[str(root/'scripts')]
from run_amazon_tiger_decider_rerank_migrated import bind_child_identity,same_process
from amazon_rerank_campaign_common import atomic_json
path=out/'controller_launch.json'
if path.exists() and same_process(json.loads(path.read_text())['process_identity']):
 print(json.dumps(json.loads(path.read_text())));raise SystemExit
script=root/'scripts/run_sidreasoner_domain_rl_rank_curriculum_queue.py'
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
    c.require(global_marker['status']=='PASS'
        and global_marker.get('schema')=='sidreasoner_domain_rl_rank_curriculum_queue_complete_v6',
        'Mirrored curriculum run is incomplete or from another experiment')
    for name,sha in global_marker['files_sha256'].items():
        path=(mirror/name).resolve()
        c.require(path.is_relative_to(mirror) and c.digest(path)==sha,'Mirrored run evidence changed')
    for domain in c.DOMAINS:
        done=c.read(mirror/'domains'/domain/'COMPLETE')
        c.require(done['status']=='PASS' and done['domain']==domain and done['epochs']==3
            and done.get('evaluation_variants')==['A','B','C']
            and done.get('curriculum_schedule')==configuration()[0]['curriculum_schedule'],
            'Wrong domain completion or curriculum evaluation coverage')
        for remote_path,sha in done['evidence_sha256'].items():
            path=mirrored_domain_evidence(remote_path,remote_out,mirror)
            c.require(c.digest(path)==sha,'Mirrored domain evidence changed')
    directory=mirror/'final_report';marker=c.read(directory/'COMPLETE')
    c.require(marker['status']=='PASS','Mirrored report is incomplete')
    for name,sha in marker['files_sha256'].items():
        path=(directory/name).resolve();c.require(path.is_relative_to(directory.resolve()) and c.digest(path)==sha,'Mirrored report bytes changed')
    from append_mixed_experiment_report import append_immutable_report
    proof=append_immutable_report(directory/'report.md','sidreasoner-domain-rl-rank-curriculum-20261018',
        'SIDReasoner 三域 A/B/C 排名提示课程 RL：80/10/10→40/30/30→0/30/70，各3epoch',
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
