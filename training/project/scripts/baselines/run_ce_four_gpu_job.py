#!/usr/bin/env python3
"""One matched CE training segment under transactional shared four-GPU locks.

The supervising V2 campaign treats this as a CPU stage. This helper alone
reserves all physical0/3/6/7, probes every card while holding all locks, and
launches one real4-rank torchrun. Partial lock/probe failures release every
reservation before waiting. It never sends a signal to any process. Lock FDs
also belong to torchrun, so a helper exit cannot expose its active GPU ranks.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/baselines'),str(ROOT/'src'),str(ROOT/'vendor/decider')]
import run_campaign_v2 as scheduler

BASE=scheduler.SHARED
GPUS=(0,3,6,7)
UUIDS={0:'GPU-ba1db9b9-c9b5-3213-2682-11361fa407f9',3:'GPU-e8436661-f249-e984-697e-32af1bceee05',
    6:'GPU-7518b3f8-f2a3-2fd7-6e9e-1af50a5ac3b8',7:'GPU-0c28699a-aae3-fd5c-a7e4-3418eefc8727'}
SCHEMA='matched_ce_four_gpu_segment_v1'
TRAINER=ROOT/'scripts/train_sidreasoner_joint_ce_control.py'
SELF=Path(__file__).resolve()


def require(value,message):
    if not value:raise ValueError(message)
def read(path):return scheduler.read(path)
def sha(path):return scheduler.digest(path)
def atomic(path,value):return scheduler.atomic_json(path,value)


def probe_gpu(gpu):
    require(gpu in GPUS,'Unauthorized gang GPU')
    response=subprocess.run(['nvidia-smi','-i',str(gpu),'-q','-x'],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=20)
    require(response.returncode==0,'Gang GPU probe failed: '+response.stderr[-500:])
    evidence=scheduler.parse_gpu_xml(response.stdout,gpu)
    card=ET.fromstring(response.stdout).find('gpu')
    require(card is not None and card.findtext('uuid')==UUIDS[gpu],'Gang physical GPU UUID changed')
    return {**evidence,'uuid':UUIDS[gpu]}


class GangReservation:
    """All four locks or none; sorted nonblocking acquisition avoids deadlock."""
    def __init__(self,shared=BASE,probe=probe_gpu):
        self.shared=Path(shared);self.probe=probe;self.handles=[];self.evidence=[]
    def acquire(self):
        require(not self.handles,'Gang reservation already held')
        (self.shared/'locks').mkdir(parents=True,exist_ok=True)
        try:
            for gpu in GPUS:
                handle=(self.shared/'locks'/f'gpu{gpu}.lock').open('a')
                try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BaseException:handle.close();raise
                self.handles.append(handle)
            # Probe only after all four flocks belong to this reservation.
            self.evidence=[self.probe(gpu) for gpu in GPUS]
            return self.evidence
        except BaseException:
            self.release();raise
    def release(self):
        for handle in reversed(self.handles):handle.close()
        self.handles=[];self.evidence=[]
    def __enter__(self):self.acquire();return self
    def __exit__(self,*_):self.release()


def validate_job(job):
    require(job.get('schema')==SCHEMA and job.get('physical_gpus')==list(GPUS),'Invalid matched CE gang job')
    require(job.get('epoch') in (1,2,3,4) and type(job.get('smoke')) is bool,'Invalid fixed CE segment')
    require(job.get('expected_update')==(job.get('stop_after_updates') if job['smoke'] else 2590*job['epoch']),
        'Gang target cursor differs from predeclared segment')
    require(not job['smoke'] or job['stop_after_updates'] in (2,4),'Only2+resume4 smoke is authorized')
    require(Path(job['train_out']).resolve().is_relative_to(BASE) and Path(job['out']).resolve().is_relative_to(BASE),
        'Gang outputs must be on the shared data3 volume')
    require(Path(job['train_out']).resolve()==BASE/'runs/joint_ce_control'/('smoke' if job['smoke'] else 'train'),
        'Fresh production and nonproduction smoke must use distinct fixed namespaces')
    require(job.get('source_sha256') and job.get('inputs_sha256'),'Gang job needs source/input closure')
    require(str(TRAINER) in job['source_sha256'] and str(SELF) in job['source_sha256'],
        'Gang job must pin its own helper and the frozen CE trainer')
    return job


def verify_job(job,path=None):
    validate_job(job)
    if path is not None:require(read(path)==job,'Immutable gang job changed')
    for mapping in (job['source_sha256'],job['inputs_sha256']):
        for name,expected in mapping.items():require(sha(name)==expected,'Pinned gang source/input changed: '+name)


def training_argv(job):
    # All scientific arguments were declared before training and are exactly
    # checked again by the frozen CE trainer against the original RL protocol.
    args=[str(BASE/'envs/response/bin/python'),'-m','torch.distributed.run','--standalone','--nnodes=1','--nproc-per-node=4',
        str(TRAINER)]
    for key in ('model','model_lock','init_adapter','data','protocol'):
        args.extend(['--'+key.replace('_','-'),str(job[key])])
    args.extend(['--out',str(job['train_out']),'--stop-after-epoch',str(job['epoch'])])
    if job['smoke']:args.extend(['--smoke','--stop-after-updates',str(job['stop_after_updates'])])
    if (Path(job['train_out'])/'run_config.json').exists():args.extend(['--resume','latest'])
    elif job.get('require_resume'):raise ValueError('This segment must resume its previous exact checkpoint')
    return args


def environment(shared=BASE):
    shared=Path(shared)
    env=scheduler.task_environment(shared,'cpu',extra={'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
        'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':':'.join(str(ROOT/name) for name in ('scripts','src','vendor/decider')),
        'NCCL_IB_DISABLE':'1','NCCL_P2P_DISABLE':'1'})
    for key,path in {'FLASHINFER_WORKSPACE_BASE':shared/'cache/flashinfer_workspace',
        'CUDA_CACHE_PATH':shared/'cache/cuda'}.items():
        path.mkdir(parents=True,exist_ok=True);env[key]=str(path)
    for key in ('WORLD_SIZE','RANK','LOCAL_RANK','MASTER_ADDR','MASTER_PORT','LOCAL_WORLD_SIZE','GROUP_RANK','ROLE_RANK'):
        env.pop(key,None)
    env['CUDA_VISIBLE_DEVICES']=','.join(map(str,GPUS));return env


def verify_resume_cursor(job):
    directory=Path(job['train_out'])
    if not (directory/'run_config.json').exists():
        require(not job.get('require_resume'),'This segment has no preceding training run');return
    import train_sidreasoner_joint_ce_control as trainer
    pointer=directory/'latest_checkpoint.txt';checkpoint=Path(pointer.read_text().strip()).resolve()
    require(checkpoint.is_relative_to(directory/'checkpoints'),'CE resume pointer escaped its fixed run')
    proof=trainer.verify_ce_adapter(checkpoint,require_production=not job['smoke'])
    lower=job.get('minimum_resume_update',0)
    require(lower<=proof['progress']['update']<=job['expected_update'],
        'CE resume cursor is before its predecessor or beyond the requested fixed epoch')


def verify_result(job):
    import train_sidreasoner_joint_ce_control as trainer
    checkpoint=Path(job['train_out'])/'checkpoints'/f"step_{job['expected_update']:08d}"
    proof=trainer.verify_ce_adapter(checkpoint,epoch=None if job['smoke'] else job['epoch'],require_production=not job['smoke'])
    progress=proof['progress'];require(proof['status']=='PASS' and progress['update']==job['expected_update'],
        'CE segment did not commit its exact requested cursor')
    require(proof['config']['smoke']==job['smoke'] and proof['config']['physical_gpus']==list(GPUS),
        'CE segment topology or smoke status differs')
    if not job['smoke']:
        require(progress['epoch']==job['epoch'] and progress['epoch_endpoint'] is True and
            progress['next_batch']==0 and progress['questions_seen']==124316*job['epoch'],
            'CE stopped before completing its exact entire epoch')
    return proof


def clean_exit_marker(job,proof):
    name='SMOKE_FINISHED.json' if job['smoke'] else 'FINISHED.json' if job['epoch']==4 else 'EPOCH_READY.json'
    marker=read(Path(job['train_out'])/name)
    require(marker['status']==Path(name).stem.lower() and marker['progress']==proof['progress'] and
        Path(marker['checkpoint']).resolve()==Path(proof['path']).resolve(),
        'Missing exact clean CE epoch/finish marker')
    return marker


def run(job_path,poll_seconds=10):
    require(0<poll_seconds<=60,'Gang polling interval must be in(0,60]')
    job_path=Path(job_path).resolve();job=read(job_path);verify_job(job,job_path)
    out=Path(job['out']).resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'helper.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'COMPLETE.json').exists():
            marker=read(out/'COMPLETE.json');proof=verify_result(job)
            require(marker['job_sha256']==sha(job_path) and marker['checkpoint_sha256']==proof['checkpoint_sha256'] and
                marker['adapter_sha256']==proof['adapter_sha256'] and
                marker['epoch_marker_sha256']==sha(out/'epoch_marker.json'),'Completed gang segment changed');return marker
        # A helper crash cannot authorize a second torchrun. Its child inherits
        # every reservation FD and remains protected until its own clean exit.
        if (out/'launched.json').exists():
            old=read(out/'launched.json');actual=scheduler.process_identity(old['process_identity']['pid'])
            require(actual is None,'Prior owned torchrun remains active; do not launch another helper')
            scheduler.verify_pins(old['input_pins'])
            proof=verify_result(job)
            atomic(out/'epoch_marker.json',clean_exit_marker(job,proof))
            result={'status':'PASS','job_sha256':sha(job_path),'checkpoint_sha256':proof['checkpoint_sha256'],
                'adapter_sha256':proof['adapter_sha256'],'recovered_only_from_complete_exact_checkpoint':True,
                'epoch_marker_sha256':sha(out/'epoch_marker.json'),
                'child_was_not_signaled':True,'time':scheduler.now()}
            atomic(out/'COMPLETE.json',result);return result
        reservation=GangReservation()
        try:
            while True:
                verify_job(job,job_path)
                try:probes=reservation.acquire()
                except (BlockingIOError,ValueError,OSError,subprocess.TimeoutExpired) as error:
                    atomic(out/'status.json',{'status':'WAITING_FOR_ALL_FOUR_GPUS','reason':str(error),
                        'physical_gpus':list(GPUS),'partial_reservations_held':0,'time':scheduler.now()})
                    time.sleep(poll_seconds);continue
                verify_job(job,job_path);verify_resume_cursor(job);argv=training_argv(job)
                # A noncooperating external job may start during hash checks.
                # Release all four rather than hold a partial wait or signal it.
                try:final_probe=[probe_gpu(gpu) for gpu in GPUS]
                except (BlockingIOError,ValueError,OSError,subprocess.TimeoutExpired) as error:
                    reservation.release()
                    atomic(out/'status.json',{'status':'WAITING_FOR_ALL_FOUR_GPUS','reason':str(error),
                        'physical_gpus':list(GPUS),'partial_reservations_held':0,'time':scheduler.now()})
                    time.sleep(poll_seconds);continue
                break
            input_pins={path:{'sha256':expected,'bytes':Path(path).stat().st_size}
                for path,expected in {**job['source_sha256'],**job['inputs_sha256'],str(job_path):sha(job_path)}.items()}
            with (out/'torchrun.log').open('ab') as log:
                child=subprocess.Popen(argv,cwd=ROOT,env=environment(),stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                    pass_fds=tuple(handle.fileno() for handle in reservation.handles))
                identity=scheduler.process_identity(child.pid)
                require(identity is not None and identity['uid']==os.getuid() and identity['argv']==argv and
                    identity['cwd']==str(ROOT) and identity['session_id']==child.pid,'Owned four-rank torchrun identity differs')
                atomic(out/'launched.json',{'schema':SCHEMA,'status':'RUNNING','job_sha256':sha(job_path),
                    'process_identity':identity,'argv':argv,'gpu_probes':probes,'final_gpu_probes':final_probe,
                    'lock_paths':[str(BASE/'locks'/f'gpu{i}.lock') for i in GPUS],
                    'lock_fds_inherited_by_torchrun':[h.fileno() for h in reservation.handles],
                    'input_pins':input_pins,'time':scheduler.now()})
                code=child.wait()
            require(code==0,'Owned four-rank CE torchrun exited '+str(code))
            verify_job(job,job_path);scheduler.verify_pins(input_pins);proof=verify_result(job)
            atomic(out/'epoch_marker.json',clean_exit_marker(job,proof))
            result={'schema':SCHEMA,'status':'PASS','job_sha256':sha(job_path),
                'checkpoint_sha256':proof['checkpoint_sha256'],'adapter_sha256':proof['adapter_sha256'],
                'epoch_marker_sha256':sha(out/'epoch_marker.json'),
                'physical_gpus':list(GPUS),'progress':proof['progress'],'child_exit_code':0,
                'child_was_not_signaled':True,'time':scheduler.now()}
            atomic(out/'COMPLETE.json',result);return result
        except BaseException as error:
            atomic(out/'FAILED.json',{'status':'FAIL','error':repr(error),'job_sha256':sha(job_path),
                'child_was_not_signaled':True,'time':scheduler.now()});raise
        finally:reservation.release()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',required=True);p.add_argument('--poll-seconds',type=float,default=10)
    a=p.parse_args(argv);print(json.dumps(run(a.job,a.poll_seconds),ensure_ascii=False))

if __name__=='__main__':main()
