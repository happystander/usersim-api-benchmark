#!/usr/bin/env python3
"""Deploy the inference-only rank-hint comparison and restore training mirroring."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time

import sidreasoner_reproduction_common as c
from run_amazon_tiger_decider_rerank_migrated import bind_child_identity, same_process

OUT = c.ROOT / 'runs/sidreasoner_rank_hint_20261016'
OLD = c.ROOT / 'runs/sidreasoner_domain_rl_var_k_20261016'
REMOTE = Path('/data4/lyq/decider_tiger_rl')
REMOTE_OUT = REMOTE / 'runs/sidreasoner_rank_hint_20261016'
STOP = False


def state(stage, **values):
    c.atomic_json(OUT / 'deployment_status.json', dict(stage=stage, time=c.now(), pid=os.getpid(), **values))


def guard():
    if STOP or (OUT / 'deployment_control.json').exists():
        raise InterruptedError('Rank-hint deployment stopped')
    c.verify_files(c.read(OUT / 'runtime_ready.json')['source_sha256'])


def command(argv, *, allowed=(0,)):
    guard()
    result = subprocess.run(list(map(str, argv)), text=True, capture_output=True)
    c.require(result.returncode in allowed, shlex.join(list(map(str, argv))) + '\n' + result.stderr[-5000:])
    return result.stdout


def ssh(args, argv):
    return command(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20',
        '-o', 'ControlPath=' + args.control_path, args.host, shlex.join(list(map(str, argv)))])


def sync(args, source, target, *options, active=False):
    transport = shlex.join(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20',
        '-o', 'ControlPath=' + args.control_path])
    return command(['rsync', '-aL', '--mkpath', '--partial', '--exclude=__pycache__',
        '--exclude=.*.tmp.*', *options, '-e', transport, source, target], allowed=(0, 24) if active else (0,))


def pause(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        guard(); time.sleep(min(1, end - time.monotonic()))


def cancel_remote(args):
    """An explicit local stop also leaves the remote training paused."""
    if not (OUT / 'remote_controller_launch.json').exists():
        return
    code = 'from pathlib import Path;import json,os;p=Path(' + repr(str(REMOTE_OUT / 'control.json')) + ');t=p.with_suffix(".tmp");t.write_text(json.dumps({"stop":True,"reason":"explicit_rank_hint_deployment_stop"})+"\\n");os.replace(t,p)'
    argv = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20',
        '-o', 'ControlPath=' + args.control_path, args.host,
        shlex.join([str(REMOTE / '.venv-decider/bin/python'), '-B', '-c', code])]
    result = subprocess.run(argv, capture_output=True, text=True)
    c.atomic_json(OUT / 'remote_cancel_request.json', dict(time=c.now(),
        returncode=result.returncode, stderr=result.stderr[-2000:]))


def restore_mirror(args):
    """Do not rerun old deployment: its frozen input receipts must not change."""
    import deploy_sidreasoner_domain_rl_var_k as old_deployment
    old_deployment.verify_runtime()
    proof = c.read(OUT / 'remote/TRAINING_RESUMED.json')
    c.require(proof.get('status') == 'PASS', 'Training has not been verified resumed')
    prior = c.read(OLD / 'deployment_launch.json')
    c.require(not same_process(prior['process_identity']), 'Previous local mirror is still running')
    control = OLD / 'deployment_control.json'
    if control.exists():
        archive = OLD / 'pause_history/rank_hint_20261016'
        archive.mkdir(parents=True, exist_ok=True)
        target = archive / ('deployment_control.' + str(time.time_ns()) + '.json')
        control.rename(target)
    script = c.ROOT / 'scripts/resume_sidreasoner_domain_rl_mirror_after_rank_hint.py'
    argv = [str(c.PYTHON), '-B', str(script), '--control-path', args.control_path, '--host', args.host]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
        PYTHONUNBUFFERED='1', PYTHONPATH=str(c.ROOT / 'scripts'))
    with (OLD / 'deployment_controller.log').open('a', buffering=1) as log:
        child = subprocess.Popen(argv, cwd=c.ROOT, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    identity = bind_child_identity(child, argv, script)
    c.require(identity is not None, 'Restored mirror exited before identity binding')
    record = dict(status='PASS', time=c.now(), command=argv, process_identity=identity,
        reason='mirror_only_after_rank_hint_evaluation')
    c.atomic_json(OLD / 'deployment_launch.json', record)
    c.atomic_json(OUT / 'mirror_resumed.json', record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='lyq@10.249.40.204')
    parser.add_argument('--control-path', required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'deployment.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def stop(*_):
            global STOP
            STOP = True
        signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
        try:
            guard(); state('syncing_rank_hint_sources')
            sync(args, str(c.ROOT) + '/', args.host + ':' + str(REMOTE) + '/',
                '--files-from=' + str(OUT / 'new_runtime_sync.txt'))
            for filename in ('campaign_config.json', 'report_config.json'):
                sync(args, str(OUT / filename), args.host + ':' + str(REMOTE_OUT / filename))
            sync(args, str(c.ROOT / 'data/processed/sidreasoner_rank_hint_20261016') + '/',
                args.host + ':' + str(REMOTE / 'data/processed/sidreasoner_rank_hint_20261016') + '/')
            # The remote campaign performs preparation inside its recovery
            # boundary, so a failed preflight also restores the paused queue.
            state('launching_remote_campaign')
            script = REMOTE / 'scripts/run_sidreasoner_rank_hint_campaign.py'
            launcher = '''import json,os,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);out=root/'runs/sidreasoner_rank_hint_20261016';sys.path.insert(0,str(root/'scripts'))
from run_amazon_tiger_decider_rerank_migrated import bind_child_identity,same_process
from sidreasoner_reproduction_common import atomic_json
f=out/'controller_launch.json'
if f.exists() and same_process(json.loads(f.read_text())['process_identity']):
 print(f.read_text());raise SystemExit
script=root/'scripts/run_sidreasoner_rank_hint_campaign.py'
argv=[str(root/'.venv-decider/bin/python'),'-B',str(script),'--config',str(out/'campaign_config.json')]
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',PYTHONPATH=str(root/'src')+':'+str(root/'vendor/decider')+':'+str(root/'scripts'))
with (out/'controller.log').open('a',buffering=1) as log:
 p=subprocess.Popen(argv,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
identity=bind_child_identity(p,argv,script);assert identity
r={'command':argv,'process_identity':identity};atomic_json(f,r);print(json.dumps(r))
'''
            launch = json.loads(ssh(args, [REMOTE / '.venv-decider/bin/python', '-B', '-c', launcher, REMOTE]))
            c.atomic_json(OUT / 'remote_controller_launch.json', launch)
            appended = False
            while True:
                code = 'from pathlib import Path;import json;p=Path(' + repr(str(REMOTE_OUT)) + ');print(json.dumps({"state":json.loads((p/"status.json").read_text()) if (p/"status.json").exists() else {},"report":(p/"final_report/COMPLETE").exists(),"resumed":(p/"TRAINING_RESUMED.json").exists(),"failed":(p/"FAILED.json").exists()}))'
                snapshot = json.loads(ssh(args, [REMOTE / '.venv-decider/bin/python', '-B', '-c', code]))
                c.atomic_json(OUT / 'remote_status_snapshot.json', snapshot)
                sync(args, args.host + ':' + str(REMOTE_OUT) + '/', str(OUT / 'remote') + '/', active=not snapshot['resumed'])
                state('remote_' + snapshot['state'].get('state', 'starting'), snapshot=snapshot)
                if snapshot['report'] and not appended:
                    directory = OUT / 'remote/final_report'; seal = c.read(directory / 'COMPLETE')
                    c.require(seal.get('status') == 'PASS', 'Incomplete rank-hint report')
                    for name, sha in seal['files_sha256'].items():
                        path = (directory / name).resolve()
                        c.require(path.is_relative_to(directory.resolve()) and c.digest(path) == sha, 'Rank-hint report seal changed')
                    from append_mixed_experiment_report import append_immutable_report
                    proof = append_immutable_report(directory / 'report.md', 'sidreasoner-rank-hint-20261016',
                        'Industrial：推理候选追加 TIGER 原排名的配对测评',
                        {str(directory / 'COMPLETE'): c.digest(directory / 'COMPLETE')}, OUT / 'report_append', root=c.ROOT)
                    c.require(proof['status'] == 'PASS', 'Rank-hint canonical report append failed')
                    appended = True
                if snapshot['resumed']:
                    restore_mirror(args)
                    c.atomic_json(OUT / 'COMPLETE', dict(status='PASS', time=c.now(),
                        evaluation_succeeded=snapshot['report'], training_resumed=True,
                        report_appended=appended, files_sha256={
                            'remote/TRAINING_RESUMED.json': c.digest(OUT / 'remote/TRAINING_RESUMED.json'),
                            'mirror_resumed.json': c.digest(OUT / 'mirror_resumed.json')}))
                    state('complete' if snapshot['report'] else 'evaluation_failed_training_resumed')
                    return
                if snapshot['state'].get('state') == 'stopped':
                    raise InterruptedError('Remote rank-hint campaign explicitly stopped')
                c.require(snapshot['state'].get('stage') != 'resume_failed',
                    'Evaluation ended, but training restoration failed; inspect the preserved remote receipt')
                pause(30)
        except BaseException as error:
            if isinstance(error, InterruptedError):
                cancel_remote(args)
            state('stopped' if isinstance(error, InterruptedError) else 'failed', error=repr(error))
            raise


if __name__ == '__main__':
    main()
