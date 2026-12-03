#!/usr/bin/env python3
"""Real four-GPU phase/epoch-boundary checks in isolated smoke directories."""
from contextlib import ExitStack
from datetime import datetime
import argparse
import fcntl
import os
import subprocess
import time

import run_decider_joint_campaign as campaign
from run_decider_latest_rating_ood import require_free_gpus


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',required=True,choices=('sft','rl'))
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();root=campaign.ROOT
    out=campaign.OUT/('smoke_'+args.phase);out.mkdir(parents=True,exist_ok=True)
    label='epoch2' if args.resume else 'epoch1'
    if (out/'run_config.json').exists()!=args.resume:
        raise ValueError('Use --resume exactly when a smoke config already exists')
    cmd=campaign.trainer_command(args.phase,2 if args.resume else 1,args.resume)
    cmd[cmd.index('--out')+1]=str(out)
    cmd[cmd.index('--log-every')+1]='1'
    cmd += ['--smoke','--train-limit','96','--validation-limit','16']
    if args.phase=='rl':
        cmd[cmd.index('--init-adapter')+1]=str(campaign.OUT/'smoke_sft/checkpoints/step_00000004')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,3,6,7',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
             TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
             PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',NCCL_IB_DISABLE='1',NCCL_P2P_DISABLE='1',
             PYTHONPATH=str(root/'src')+':'+str(root/'vendor/decider'))
    with ExitStack() as stack:
        for path in (out/'controller.lock',root/'logs/runs/kev_gpu0_7.lock',root/'logs/runs/decider_gpu5_6.lock'):
            lock=stack.enter_context(path.open('a'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        campaign.atomic(out/(label+'_gpu_preflight.json'),require_free_gpus(campaign.DEVICES))
        log=stack.enter_context((out/(label+'_torchrun.log')).open('a',buffering=1))
        begin=time.monotonic()
        child=subprocess.Popen(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            campaign.atomic(out/(label+'_launch.json'),{'pid':child.pid,'command':cmd,'started_at':campaign.now()})
            code=child.wait()
        finally:
            if child.poll() is None:
                try:
                    campaign.atomic(out/'control.json',{'stop':True,'reason':'smoke_launcher_exit'})
                    try:child.wait(timeout=180)
                    except subprocess.TimeoutExpired:campaign.terminate_owned(child)
                except BaseException:
                    campaign.terminate_owned(child)
                    raise
        result={'returncode':code,'elapsed_s':time.monotonic()-begin,'finished_at':campaign.now()}
        campaign.atomic(out/(label+'_exit.json'),result)
        print(result,flush=True)
        if code:raise SystemExit(code)


if __name__=='__main__':main()
