#!/usr/bin/env python3
"""Own the fresh-v8 joint-SFT -> RL campaign and four mandatory epoch OOD gates."""
from contextlib import ExitStack, contextmanager
from datetime import datetime
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
OUT = ROOT / 'runs/decider_joint_sft210k_then_rl50k_20261007'
PYTHON = ROOT / '.venv-decider/bin/python'
SFT_DATA = ROOT / 'data/processed/decider_joint_stage1_stage2_210k_20261007'
RL_DATA = ROOT / 'data/processed/decider_stage3_new50k_hist51_20261006/native'
MODEL = ROOT / 'data/models/decider_2b_v8'
DEVICES = (0, 3, 6, 7)
STEPS = {'sft': (4375, 8750), 'rl': (1042, 2084)}
COUNTS = {'sft': 210000, 'rl': 50000}
MICRO_TOKENS = {'sft': 100480, 'rl': 120576}
OWNED_CONTROLLER = False


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with tmp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    tmp.replace(path)


def status(state, stage=None, **extra):
    atomic(OUT / 'campaign_status.json', {'state': state, 'stage': stage, 'pid': os.getpid(), 'updated_at': now(), **extra})


@contextmanager
def failure_status_guard():
    """Publish failures while this controller still owns the file/GPU locks."""
    try:
        yield
    except Exception:
        status('failed', error=traceback.format_exc())
        raise


def trainer_command(phase, epoch, resume=False):
    if phase not in STEPS or epoch not in (1, 2):
        raise ValueError('Unknown authorized phase or epoch')
    cmd = [str(ROOT / '.venv-decider/bin/torchrun'), '--standalone', '--nproc_per_node=4',
           str(ROOT / f'scripts/train_decider_joint_{phase}.py'), '--model', str(MODEL),
           '--data', str(SFT_DATA if phase == 'sft' else RL_DATA), '--out', str(OUT / phase),
           '--epochs', '2', '--global-batch', '48', '--max-length', '10000',
           '--micro-max-rows', '12', '--micro-max-tokens', str(MICRO_TOKENS[phase]),
           '--eval-micro-max-rows', '12', '--eval-micro-max-tokens', '120576',
           '--gradient-checkpointing', 'on', '--lr', '0.00001' if phase == 'sft' else '0.000001',
           '--warmup', '150' if phase == 'sft' else '50', '--log-every', '10']
    if phase == 'rl':
        cmd += ['--init-adapter', str(OUT / 'sft/checkpoints/step_00008750')]
    if epoch == 1:
        cmd += ['--stop-after-epoch', '1']
    if resume:
        cmd += ['--resume', 'auto']
    return cmd


def ood_command(phase, epoch):
    label = f'{phase}_epoch{epoch}'
    return [str(PYTHON), str(ROOT / 'scripts/evaluate_decider_joint_epoch_ood.py'),
            '--adapter', str(OUT / phase / 'checkpoints' / f'step_{STEPS[phase][epoch-1]:08d}'),
            '--out', str(OUT / 'ood' / label), '--label', label, '--parent-locks-held']


def freeze():
    sources = {}
    evidence = {}
    def add_source(name, digest):
        if name in sources and sources[name] != digest:
            raise ValueError('Source differs between frozen components: ' + name)
        sources[name] = digest
    for phase in ('sft', 'rl'):
        directory = OUT / ('smoke_' + phase)
        audit = read(directory / 'smoke_audit.json')
        if audit.get('status') != 'PASS' or audit.get('physical_devices') != list(DEVICES) or not audit.get('epoch_boundary_resume_verified'):
            raise ValueError('Real four-GPU epoch-boundary smoke proof required: ' + phase)
        config = read(directory / 'run_config.json')
        if config['global_batch'] != 48 or config['micro_max_rows'] != 12 or config['micro_max_tokens'] != MICRO_TOKENS[phase]:
            raise ValueError('Smoke batch configuration differs')
        for name, digest in config['source_sha256'].items():
            if name in sources and sources[name] != digest:
                raise ValueError('Training sources differ between phase smoke runs: ' + name)
            add_source(name, digest)
        for path in (directory / 'smoke_audit.json', directory / 'run_config.json'):
            evidence[str(path)] = sha(path)
    for phase, key in (('sft', 'auditor_sha256'), ('rl', 'audit_code_sha256')):
        name = f'scripts/audit_decider_joint_{phase}_smoke.py'
        digest = sha(ROOT / name)
        if read(OUT / ('smoke_' + phase) / 'smoke_audit.json').get(key) != digest:
            raise ValueError('Smoke auditor changed: ' + phase)
        add_source(name, digest)
    for name in ('scripts/prepare_decider_joint_sft.py', 'scripts/monitor_decider_joint_campaign.py',
                 'scripts/run_decider_joint_campaign.py', 'scripts/evaluate_decider_joint_epoch_ood.py',
                 'scripts/run_decider_latest_rating_ood.py', 'scripts/append_mixed_experiment_report.py'):
        add_source(name, sha(ROOT / name))
    spec = importlib.util.spec_from_file_location('joint_ood_freeze', ROOT / 'scripts/evaluate_decider_joint_epoch_ood.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    for name in module.SOURCES:
        add_source(str(Path(name).relative_to(ROOT)) if Path(name).is_absolute() else str(name), sha(ROOT / name))
    for path in module.EVIDENCE_PATHS:
        path = Path(path).resolve(); evidence[str(path)] = sha(path)
    for data in (SFT_DATA, RL_DATA):
        audit = read(data / 'data_audit.json')
        if audit.get('status') != 'PASS':
            raise ValueError('Data preparation audit failed')
        for name in ('manifest.json','COMPLETE','data_audit.json','train_selection.jsonl','validation_selection.jsonl'):
            evidence[str(data/name)] = sha(data/name)
        for group in ('evidence_sha256','exclusion_evidence_sha256','component_proofs_sha256'):
            for name, digest in audit.get(group,{}).items():
                if sha(name) != digest:
                    raise ValueError('Data evidence drifted: ' + name)
                evidence[name] = digest
    for name in ('user_request.json','previous_run_stop.json'):
        evidence[str(OUT/name)] = sha(OUT/name)
    for name,digest in sources.items():
        if sha(ROOT/name) != digest:
            raise ValueError('Source changed since smoke: ' + name)
    plan = {'schema':'decider_joint_sft210k_rl50k_epoch_ood_v1', 'physical_devices':list(DEVICES),
            'initialization':'original un-RL Decider2Bv8; fresh LoRA', 'epochs_per_phase':2,
            'source_sha256':sources,'evidence_sha256':evidence,
            'train_commands':{f'{p}_epoch{e}':trainer_command(p,e,e==2) for p in STEPS for e in (1,2)},
            'ood_commands':{f'{p}_epoch{e}':ood_command(p,e) for p in STEPS for e in (1,2)},
            'phase_steps':STEPS,'phase_train_counts':COUNTS,
            'automatic_restart':False,'epoch_transition':'train -> full three-domain OOD -> resume next epoch',
            'ood_policy':'report every epoch; do not select initialization/checkpoint by OOD scores'}
    path = OUT/'campaign_plan.json'
    if path.exists() and read(path) != json.loads(json.dumps(plan)):
        raise ValueError('Existing frozen plan differs')
    atomic(path,plan)
    return plan


def verify_plan():
    plan = read(OUT/'campaign_plan.json')
    for name,digest in plan['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Frozen source drifted: ' + name)
    for name,digest in plan['evidence_sha256'].items():
        if sha(name) != digest:
            raise ValueError('Frozen evidence drifted: ' + name)
    if plan['train_commands'] != {f'{p}_epoch{e}':trainer_command(p,e,e==2) for p in STEPS for e in (1,2)}:
        raise ValueError('Training command changed')
    if plan['ood_commands'] != {f'{p}_epoch{e}':ood_command(p,e) for p in STEPS for e in (1,2)}:
        raise ValueError('OOD command changed')
    return plan


def completed_epoch(phase,epoch):
    run = OUT/phase
    ckpt = run/'checkpoints'/f'step_{STEPS[phase][epoch-1]:08d}'
    if not (ckpt/'COMPLETE').exists():
        return False
    marker=read(ckpt/'COMPLETE');progress=read(ckpt/'progress.json')
    for filename,key in (('adapter_model.safetensors','adapter_sha256'),('run_config.json','run_config_sha256')):
        if sha(ckpt/filename)!=marker[key]:
            raise ValueError('Checkpoint identity mismatch')
    for filename,key in (('progress.json','progress_sha256'),('trainer_state.pt','trainer_state_sha256')):
        if key in marker and sha(ckpt/filename)!=marker[key]:
            raise ValueError('Checkpoint training state changed')
    if (progress['update'],progress['epoch'],progress['questions_seen'],progress['next_batch'],progress['last_eval_step']) != (
            STEPS[phase][epoch-1],epoch,COUNTS[phase]*epoch,0,STEPS[phase][epoch-1]):
        return False
    if epoch==2:
        if not (run/'FINISHED.json').exists():
            return False
        if read(run/'FINISHED.json')['progress'] != progress:
            raise ValueError('Final marker differs from final epoch checkpoint')
    return True


def publish_monitor():
    result=subprocess.run([str(PYTHON),str(ROOT/'scripts/monitor_decider_joint_campaign.py'),'--out',str(OUT)],
                          cwd=ROOT,capture_output=True,text=True,timeout=90)
    if result.returncode:
        raise RuntimeError(result.stderr[-3000:])


def stop_file():
    control = read(OUT/'control.json') if (OUT/'control.json').exists() else {}
    return control.get('stop') or control.get('action') in ('stop','save_and_stop')


def terminate_owned(child):
    if child.poll() is None:
        try: os.killpg(child.pid,signal.SIGTERM)
        except ProcessLookupError: pass
        try: child.wait(timeout=90)
        except subprocess.TimeoutExpired:
            try: os.killpg(child.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            child.wait()


def run_child(label,command,training_phase,env,interrupted):
    child=None; cancel=False; stop_time=None; next_monitor=0
    with (OUT/(label+'.log')).open('a',buffering=1) as stream:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,
                               stderr=subprocess.STDOUT,start_new_session=True)
        try:
            atomic(OUT/(label+'_launch.json'),{'pid':child.pid,'command':command,'started_at':now()})
            while child.poll() is None:
                cancel |= bool(interrupted() or stop_file())
                if cancel and stop_time is None:
                    stop_time=time.monotonic()
                    if training_phase:
                        atomic(OUT/training_phase/'control.json',{'stop':True,'reason':'joint_campaign_user_stop','requested_at':now()})
                    else:
                        try:os.killpg(child.pid,signal.SIGTERM)
                        except ProcessLookupError:pass
                if stop_time and time.monotonic()-stop_time>300:
                    terminate_owned(child)
                if time.monotonic()>=next_monitor:
                    error=None
                    try: publish_monitor()
                    except Exception as exc: error=str(exc)
                    status('stopping' if cancel else 'running',label,child_pid=child.pid,monitor_error=error)
                    next_monitor=time.monotonic()+60
                time.sleep(2)
            code=child.wait()
        finally:
            if child.poll() is None:
                if training_phase:
                    try:
                        atomic(OUT/training_phase/'control.json',{'stop':True,'reason':'controller_exit','requested_at':now()})
                        try:child.wait(timeout=180)
                        except subprocess.TimeoutExpired:terminate_owned(child)
                    except BaseException:
                        terminate_owned(child)
                        raise
                else:terminate_owned(child)
    atomic(OUT/(label+'_exit.json'),{'returncode':code,'cancelled':cancel,'finished_at':now()})
    if cancel:
        return False
    if code:
        raise RuntimeError(f'{label} failed with return code {code}')
    return True


def append_epoch_report(label):
    from append_mixed_experiment_report import append_immutable_report
    path=OUT/'ood'/label
    if not (path/'COMPLETE').exists():
        raise ValueError('No complete epoch OOD report')
    files=[path/'COMPLETE',path/'comparison.json',path/'paired_audit.json',path/'epoch_config.json']
    result=append_immutable_report(path/'report.md','decider-joint-20261007-'+label.replace('_','-'),
                                  'Decider 联合监督→RL：'+label+' 三域评测',
                                  {str(p):sha(p) for p in files},path/'report_append')
    atomic(path/'report_append_result.json',result)


def finalize():
    from append_mixed_experiment_report import append_immutable_report
    publish_monitor()
    seal=OUT/'final_report_seal.json'
    if not seal.exists():
        for suffix in ('.json','.png'):
            shutil.copy2(OUT/('monitor'+suffix),OUT/('final_report'+suffix))
        (OUT/'final_report.md').write_text((OUT/'monitor.md').read_text().replace('monitor.png','final_report.png').replace('monitor.json','final_report.json'))
        atomic(seal,{'files':{name:sha(OUT/name) for name in ('final_report.md','final_report.json','final_report.png')}})
    for name,digest in read(seal)['files'].items():
        if sha(OUT/name)!=digest:raise ValueError('Final report seal changed')
    result=append_immutable_report(OUT/'final_report.md','decider-joint-sft210k-rl50k-20261007',
                                  'Decider 原始v8联合监督210k两轮与RL50k两轮',
                                  {str(p):sha(p) for p in (OUT/'campaign_plan.json',OUT/'sft/FINISHED.json',OUT/'rl/FINISHED.json',seal)},
                                  OUT/'report_append')
    atomic(OUT/'COMPLETE',{'status':'PASS','finished_at':now(),'sft_epochs':2,'rl_epochs':2,'ood_reports':4,'report_append':result})


def run(resume=False):
    global OWNED_CONTROLLER
    plan=verify_plan();interrupted=False
    def signal_stop(signum,frame):
        nonlocal interrupted
        interrupted=True
    signal.signal(signal.SIGTERM,signal_stop);signal.signal(signal.SIGINT,signal_stop)
    with ExitStack() as stack:
        for path in (OUT/'controller.lock',ROOT/'logs/runs/kev_gpu0_7.lock',ROOT/'logs/runs/decider_gpu5_6.lock'):
            lock=stack.enter_context(path.open('a'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        OWNED_CONTROLLER=True
        stack.enter_context(failure_status_guard())
        if (OUT/'COMPLETE').exists():raise ValueError('Campaign is already complete')
        if (OUT/'started.json').exists()!=resume:raise ValueError('Existing campaign requires explicit --resume')
        if stop_file():raise ValueError('Review and clear pending campaign stop before resume')
        from run_decider_latest_rating_ood import require_free_gpus
        atomic(OUT/'launch_gpu_snapshot.json',require_free_gpus(DEVICES))
        if not (OUT/'started.json').exists():atomic(OUT/'started.json',{'started_at':now(),'plan_sha256':sha(OUT/'campaign_plan.json')})
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,3,6,7',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                 TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                 PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',NCCL_IB_DISABLE='1',NCCL_P2P_DISABLE='1',
                 PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'vendor/decider'))
        for phase in ('sft','rl'):
            for epoch in (1,2):
                label=f'{phase}_epoch{epoch}'
                verify_plan()
                if interrupted or stop_file():status('stopped',label);return
                if not completed_epoch(phase,epoch):
                    control=read(OUT/phase/'control.json') if (OUT/phase/'control.json').exists() else {}
                    if control.get('stop') or control.get('action') in ('stop','save_and_stop'):
                        raise ValueError('Review and clear pending '+phase+' stop before resume')
                    require_free_gpus(DEVICES)
                    command=trainer_command(phase,epoch,(OUT/phase/'run_config.json').exists())
                    if not run_child(label+'_train',command,phase,env,lambda:interrupted):status('stopped',label);return
                    if not completed_epoch(phase,epoch):
                        if (OUT/phase/'STOPPED.json').exists():status('stopped',label);return
                        raise ValueError('Trainer exited without exact epoch checkpoint/validation')
                if interrupted or stop_file():status('stopped',label);return
                require_free_gpus(DEVICES)
                # Re-running the wrapper audits a completed result or resumes its journal, never silently skips integrity checks.
                if not run_child(label+'_ood',ood_command(phase,epoch),None,env,lambda:interrupted):status('stopped',label);return
                append_epoch_report(label)
                atomic(OUT/(label+'_COMPLETE.json'),{'finished_at':now(),'checkpoint':str(OUT/phase/'checkpoints'/f'step_{STEPS[phase][epoch-1]:08d}'),
                                                   'ood_complete_sha256':sha(OUT/'ood'/label/'COMPLETE')})
        status('training_and_ood_complete','finalizing')
        finalize();status('complete','complete')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.prepare:
        freeze();print(json.dumps({'status':'PASS','plan':str(OUT/'campaign_plan.json')}))
    else:
        run(args.resume)


if __name__=='__main__':main()
