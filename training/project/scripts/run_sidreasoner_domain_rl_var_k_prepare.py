#!/usr/bin/env python3
"""CPU Top-14 train ranking and per-example uniformly random K=8..14 caches."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import sidreasoner_reproduction_common as c
from run_amazon_tiger_decider_rerank_migrated import bind_child_identity,stop_child,same_process

OUT=c.ROOT/'runs/sidreasoner_domain_rl_var_k_20261016'
DATA=c.ROOT/'data/processed/sidreasoner_domain_rl_var_k_20261016'
FIXED_DATA=c.ROOT/'data/processed/sidreasoner_domain_rl_20261016'
ORIGINAL=c.ROOT/'runs/sidreasoner_tiger_decider_20261015'
SOURCES=('scripts/run_sidreasoner_domain_rl_var_k_prepare.py','scripts/rank_sidreasoner_domain_rl_top14.py',
    'scripts/build_sidreasoner_domain_rl_var_k_cache.py','src/decider_usersim/sidreasoner_domain_rl_var_k_data.py',
    'scripts/build_decider_sidreasoner_cache.py','src/decider_usersim/sidreasoner_rerank.py',
    'src/decider_usersim/sidreasoner_var_k_rerank.py',
    'src/decider_usersim/amazon_natural_rerank.py','src/decider_usersim/sidreasoner_tiger.py',
    'scripts/train_tiger_sidreasoner.py','scripts/rank_tiger_sidreasoner.py','scripts/prepare_tiger_sidreasoner.py',
    'vendor/decider/decider/prompt.py')
STOP=False


def guard(plan):
    if STOP or (OUT/'prepare_control.json').exists():raise InterruptedError('CPU preparation stop requested')
    c.verify_files(plan['source_sha256'])


def child(command,stage,plan):
    guard(plan);command=list(map(str,command));script=next(s for s in command if s.endswith('.py'))
    path=OUT/'prepare_logs'/(stage+'.log');path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',buffering=1) as log:
        process=subprocess.Popen(command,cwd=c.ROOT,env=dict(c.environment(()),OMP_NUM_THREADS='4',
            MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1'),stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        identity=bind_child_identity(process,command,script)
        if identity is None:
            c.require(process.returncode==0,'Failed before process binding: '+stage);return
        c.atomic_json(OUT/'prepare_launches'/(stage+'.json'),{'command':command,'time':c.now(),'process_identity':identity})
        try:
            while process.poll() is None:
                guard(plan)
                try:process.wait(timeout=1)
                except subprocess.TimeoutExpired:pass
            c.require(process.returncode==0,'Preparation failed: '+stage+'; '+str(path))
        except BaseException:
            c.atomic_json(OUT/'prepare_launches'/(stage+'.stop_audit.json'),stop_child(process,command,identity))
            raise


def prepare_domain(domain,plan):
    finished=ORIGINAL/'tiger'/domain/'FINISHED.json';finish=c.read(finished)
    for split in ('train',):
        ranked=OUT/'ranked'/split/domain
        if not (ranked/'COMPLETE').exists():
            existing_launch=OUT/'top14_rank_launches'/(domain+'.json')
            while existing_launch.exists() and same_process(c.read(existing_launch)['process_identity']) and not (ranked/'COMPLETE').exists():
                guard(plan);time.sleep(1)
        if not (ranked/'COMPLETE').exists():
            command=[c.PYTHON,'-B',c.ROOT/'scripts/rank_sidreasoner_domain_rl_top14.py',
                '--data',c.DATA/domain,'--checkpoint',finish['best_checkpoint'],
                '--tiger-finished',finished,'--expected-finished-sha256',c.digest(finished),
                '--out',ranked,'--split',split,'--cpu','--cpu-threads',4,'--batch-size',128]
            if (ranked/'run_config.json').exists():command.append('--resume')
            child(command,'rank_'+split+'_'+domain,plan)
        c.verify_seal(ranked)
        target=DATA/split/domain
        if split=='train':
            command=[c.PYTHON,'-B',c.ROOT/'scripts/build_sidreasoner_domain_rl_var_k_cache.py',
                '--domain',domain,'--data',c.DATA/domain,'--rankings',ranked/'predictions.jsonl',
                '--model',c.MODEL,'--out',target,'--seed',20261016,'--tiger-finished',finished]
            if (target/'COMPLETE').exists():command.append('--resume')
            child(command,'native_train_'+domain,plan)
        elif not (target/'COMPLETE').exists():
            child([c.PYTHON,'-B',c.ROOT/'scripts/build_decider_sidreasoner_cache.py',
                '--data',c.DATA/domain,'--rankings',ranked/'predictions.jsonl','--model',c.MODEL,
                '--out',target,'--labels-out',DATA/'labels'/split/domain,'--split',split,'--seed',42],
                'native_validation_'+domain,plan)
        c.verify_seal(target)
    # Reuse the exact fixed natural Top-10 validation cohort for comparability.
    for source,target in ((FIXED_DATA/'validation'/domain,DATA/'validation'/domain),
                          (FIXED_DATA/'labels/validation'/domain,DATA/'labels/validation'/domain)):
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.is_symlink():c.require(target.resolve()==source.resolve(),'Validation link changed')
        else:
            c.require(not target.exists(),'Unexpected variable-K validation output')
            target.symlink_to(source.resolve(),target_is_directory=True)
        c.verify_seal(target)
    c.atomic_json(OUT/'prepare_domains'/(domain+'.json'),{'status':'PASS','time':c.now(),
        'train_count':plan['counts'][domain],'train_manifest_sha256':c.digest(DATA/'train'/domain/'manifest.json'),
        'validation_manifest_sha256':c.digest(DATA/'validation'/domain/'manifest.json'),
        'gt_injected_count':c.read(DATA/'train'/domain/'manifest.json')['gt_injected_count']})


def main():
    global STOP
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def stopped(*_):
            global STOP
            STOP=True
        signal.signal(signal.SIGTERM,stopped);signal.signal(signal.SIGINT,stopped)
        plan={'schema':'sidreasoner_domain_rl_var_k_cpu_prepare_v4',
            'counts':{'amazon_industrial':36259,'amazon_games':49133,'amazon_office':38924},
            'source_sha256':{str(c.ROOT/name):c.digest(c.ROOT/name) for name in SOURCES},
            'data':str(c.DATA),'out':str(OUT),'cpu_threads_per_domain':4,
            'candidate_pool':'Validation-selected TIGER beam14, per-sample K uniform8..14, no seen mask',
            'train_injection':'Uniformly random replacement only when GT SID missing, followed by independent option shuffle',
            'validation_test_injection':False}
        path=OUT/'prepare_plan.json'
        if path.exists():c.require(c.read(path)==plan,'Frozen CPU preparation changed')
        else:c.atomic_json(path,plan)
        c.atomic_json(OUT/'prepare_status.json',{'state':'running','time':c.now(),'pid':os.getpid()})
        try:
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures=[pool.submit(prepare_domain,domain,plan) for domain in c.DOMAINS]
                errors=[]
                for future in as_completed(futures):
                    try:future.result()
                    except BaseException as error:errors.append(error);STOP=True
                if errors:raise errors[0]
            guard(plan)
            c.atomic_json(OUT/'PREPARED',{'status':'PASS','time':c.now(),'plan_sha256':c.digest(path),
                'domain_receipts':{domain:c.digest(OUT/'prepare_domains'/(domain+'.json')) for domain in c.DOMAINS}})
            c.atomic_json(OUT/'prepare_status.json',{'state':'complete','time':c.now(),'pid':os.getpid()})
        except BaseException as error:
            c.atomic_json(OUT/'prepare_status.json',{'state':'stopped' if isinstance(error,InterruptedError) else 'failed',
                'time':c.now(),'pid':os.getpid(),'error':repr(error)})
            raise


if __name__=='__main__':main()
