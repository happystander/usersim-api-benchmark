#!/usr/bin/env python3
"""Isolated three-GPU, four-arm test of the TIGER-prior soft target objective.

Each GPU runs one independent domain. All arms restart at SFT4375 and keep the
same three full author-data epochs and sealed A/B/C curriculum. This controller
never stops, resumes or modifies the separate A800 rank-curriculum experiment.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
from decider_usersim.runtime import atomic_json, sha256_file

DEFAULT_OUT = ROOT / 'runs/sidreasoner_tiger_prior_soft_20261018'
DATA = ROOT / 'data/processed/sidreasoner_domain_rl_rank_curriculum_20261018'
ARCHIVE = ROOT / 'archives/l20_return_20261015/root'
MODEL = ARCHIVE / 'data/models/decider_2b_v8'
MODEL_LOCK = ARCHIVE / 'configs/decider_model_lock.json'
SFT = ARCHIVE / 'runs/decider_joint_sft210k_then_rl50k_20261007/sft/checkpoints/step_00004375'
DOMAINS = ('amazon_industrial', 'amazon_games', 'amazon_office')
GPU_ASSIGNMENTS = {
    'amazon_industrial': (3, 'GPU-e8436661-f249-e984-697e-32af1bceee05'),
    'amazon_games': (6, 'GPU-7518b3f8-f2a3-2fd7-6e9e-1af50a5ac3b8'),
    'amazon_office': (7, 'GPU-0c28699a-aae3-fd5c-a7e4-3418eefc8727'),
}
ARMS = ('tiltsoft', 'tilt01', 'uniform', 'current')
PYTHON = ROOT / '.venv-decider/bin/python'
_REPORT_LOCK = threading.Lock()


def read(path): return json.loads(Path(path).read_text())
def now(): return datetime.now().astimezone().isoformat(timespec='seconds')
def require(condition, message):
    if not condition: raise ValueError(message)


def environment(gpu=None):
    if gpu and gpu.startswith('GPU-'):
        gpu = str(next(index for index, uuid in GPU_ASSIGNMENTS.values() if uuid == gpu))
    value = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
        PYTHONPATH=':'.join(str(ROOT / p) for p in ('scripts','src','vendor/decider')),
        OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false',
        NCCL_IB_DISABLE='1', NCCL_P2P_DISABLE='1', CUDA_VISIBLE_DEVICES=gpu or '')
    for key in ('WORLD_SIZE','RANK','LOCAL_RANK','MASTER_ADDR','MASTER_PORT'): value.pop(key, None)
    return value


def seals(directory):
    directory = Path(directory); marker = read(directory / 'COMPLETE')
    require(marker.get('status') == 'PASS', 'Output is not complete: ' + str(directory))
    files = marker.get('files_sha256')
    require(isinstance(files,dict) and bool(files), 'Empty output seal: ' + str(directory))
    for name, expected in files.items():
        path = (directory / name).resolve()
        require(path.is_relative_to(directory.resolve()) and sha256_file(path) == expected,
                'Output seal changed: ' + str(path))
    return marker


def labels(domain, split):
    if split == 'test': return ROOT / 'runs/sidreasoner_tiger_decider_20261015/labels/test' / domain
    return ROOT / 'data/processed/sidreasoner_domain_rl_var_k_20261016/labels/validation' / domain


def train_args(out, domain, arm, epoch, *, prepare=False):
    run = Path(out) / 'train' / domain / arm
    args = [str(PYTHON), '-B', str(ROOT / 'scripts/train_sidreasoner_tiger_prior.py'),
        '--model', str(MODEL), '--model-lock', str(MODEL_LOCK), '--init-adapter', str(SFT),
        '--data', str(DATA / 'train' / domain), '--out', str(run), '--domain', domain,
        '--arm', arm, '--rho', '.7', '--reward-scale', '.5', '--tiger-temperature', '1',
        '--extra-kl', '.001', '--micro-max-rows', '12', '--micro-max-tokens', '24576',
        '--stop-after-epoch', str(epoch)]
    if prepare: args.append('--prepare-only')
    elif (run / 'run_config.json').exists(): args += ['--resume','latest']
    return args


def evaluation_args(out, domain, arm, epoch, variant, split, adapter, *, prepare=False):
    evaluation = Path(out) / 'eval' / domain / arm / variant / f'epoch{epoch}' / split
    args = [str(PYTHON), '-B', str(ROOT / 'scripts/evaluate_sidreasoner_tiger_prior.py'), 'evaluate',
        '--model', str(MODEL), '--model-lock', str(MODEL_LOCK), '--adapter', str(adapter),
        '--data', str(DATA / 'eval' / variant / split / domain), '--out', str(evaluation),
        '--domain', domain, '--arm', 'tiltsoft' if epoch == 0 else arm,
        '--epoch', str(epoch), '--variant', variant, '--device', str(GPU_ASSIGNMENTS[domain][0]),
        '--micro-max-rows', '12', '--micro-max-tokens', '32768']
    if prepare: args.append('--prepare-only')
    elif (evaluation / 'run_config.json').exists(): args.append('--resume')
    return args, evaluation


def runtime_sources():
    import train_sidreasoner_tiger_prior as training
    import evaluate_sidreasoner_tiger_prior as evaluation
    import evaluate_sidreasoner_tiger_prior_ood as ood
    return sorted(set((*training.SOURCES, *evaluation.SOURCES, *ood.SOURCES,
        'scripts/run_sidreasoner_tiger_prior_experiment.py', 'scripts/append_mixed_experiment_report.py',
        'scripts/report_sidreasoner_domain_rl_rank_curriculum.py',
        'scripts/report_sidreasoner_tiger_prior_comparisons.py')))


def prepare(out):
    import train_sidreasoner_tiger_prior as training
    from evaluate_sidreasoner_tiger_prior_ood import CACHE_PATHS
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    data_identity = {}
    for domain in DOMAINS:
        for epoch in (1,2,3):
            path = DATA / 'train' / domain / f'epoch{epoch}'
            data_identity[str(path)] = {name: sha256_file(path / name) for name in ('manifest.json','COMPLETE')}
        for split in ('validation','test'):
            for variant in ('A','B','C'):
                path = DATA / 'eval' / variant / split / domain
                data_identity[str(path)] = {name:sha256_file(path / name) for name in ('manifest.json','COMPLETE')}
            data_identity[str(labels(domain,split))] = {name:sha256_file(labels(domain,split)/name) for name in ('manifest.json','COMPLETE')}
    for path in CACHE_PATHS.values(): data_identity[str(path)] = {name:sha256_file(path/name) for name in ('manifest.json','COMPLETE')}
    source = {name:sha256_file(ROOT/name) for name in runtime_sources()}
    config = {'schema':'sidreasoner_tiger_prior_experiment_v1', 'out':str(out),
        'source_sha256':source, 'inputs':data_identity, 'model':str(MODEL),
        'base_files_sha256':training.verify_base(MODEL, MODEL_LOCK),
        'sft4375_identity':training.verify_initial_adapter(SFT), 'init_and_reference':str(SFT),
        'domain_gpu_assignments':{d:{'physical_gpu':i,'uuid':u} for d,(i,u) in GPU_ASSIGNMENTS.items()},
        'arms':list(ARMS), 'epochs':3, 'rho':.7, 'reward_scale':.5, 'tiger_temperature':1., 'extra_kl':.001,
        'data_recipe':'full author train; unchanged K8..14, candidate shuffle, ABC and natural1/injected.1',
        'candidate_score':'candidate_tiger_scores, remapped by SID into prompt order; never inherited candidate_scores',
        'primary_in_domain':'full validation/test natural Top10, variant C; A/B diagnostics',
        'ood':'all seven fixed historical cohorts after every fixed epoch, no test-based model or hyperparameter selection',
        'total_indomain_inferences':18+4*3*3*6, 'total_ood_inferences':2+4*3*3*2,
        'runtime_topology':'three independent single-GPU domains; arms sequential within domain',
        'separate_a800_job':'unchanged, no control or process signals sent',
        'interpretation':'one rho/one seed exploratory experiment; TIGER benefit requires beating both uniform and tilt01'}
    path = out / 'experiment_config.json'
    if path.exists(): require(read(path) == config, 'Immutable experiment/source/inputs changed')
    else:
        atomic_json(path,config)
        for name in source:
            target = out / 'provenance' / name; target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((ROOT/name).read_bytes())
    atomic_json(out / 'PREPARED.json', {'status':'PASS','config_sha256':sha256_file(path),'time':now(), 'cuda_loaded':False})
    return config


def verify_frozen(config):
    for name, expected in config['source_sha256'].items(): require(sha256_file(ROOT/name) == expected,'Frozen source changed: '+name)
    for directory, files in config['inputs'].items():
        for name, expected in files.items(): require(sha256_file(Path(directory)/name) == expected,'Frozen input changed: '+directory+'/'+name)


def probe_gpu(index, uuid):
    info = subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],
                          capture_output=True,text=True,check=True).stdout
    entries = {int(v[0]):v for line in info.splitlines() if len(v:=[x.strip() for x in line.split(',')]) == 4}
    values = entries[index]; require(values[1] == uuid,'Physical GPU identity changed')
    compute = subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],
                             capture_output=True,text=True,check=True).stdout
    busy = any(line.split(',')[0].strip() == uuid for line in compute.splitlines())
    if busy or int(values[2]) >= 512 or int(values[3]) > 5: raise BlockingIOError('GPU is occupied: '+str(index))
    return {'physical_gpu':index,'uuid':uuid,'used_mib':int(values[2]),'utilization':int(values[3]),'time':now()}


class Controller:
    def __init__(self, out, config):
        self.out, self.config = Path(out), config
        self.stop = threading.Event(); self.status_lock = threading.RLock()
        self.state = {'schema':'sidreasoner_tiger_prior_status_v1','pid':os.getpid(),'state':'running',
                      'domains':{d:{'state':'pending'} for d in DOMAINS}}

    def status(self, domain, **fields):
        with self.status_lock:
            self.state['domains'][domain].update(fields); self.state['time'] = now()
            atomic_json(self.out / 'status.json', self.state)

    def command(self, command, domain, stage, gpu=None):
        require(not self.stop.is_set(), 'Controller stop requested')
        verify_frozen(self.config)
        if gpu is not None:
            index, uuid = GPU_ASSIGNMENTS[domain]
            probe_gpu(index, uuid)
        logdir=self.out/'logs'/domain; logdir.mkdir(parents=True,exist_ok=True)
        logfile=logdir/(stage+'.log')
        self.status(domain,state='running',stage=stage)
        with logfile.open('a') as handle:
            child=subprocess.Popen(command,cwd=ROOT,env=environment(gpu),stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
            self.status(domain,child_pid=child.pid,command=command,log=str(logfile))
            sent=False
            stop_sent_at=None
            while child.poll() is None:
                if self.stop.is_set() and not sent:
                    child.send_signal(signal.SIGTERM); sent=True; stop_sent_at=time.monotonic()
                if stop_sent_at is not None and time.monotonic()-stop_sent_at > 600:
                    # This exact Popen child is still alive; never signal another user's PID.
                    child.kill()
                time.sleep(1)
            require(child.returncode == 0, f'{stage} failed (exit {child.returncode}); see {logfile}')
            require(not self.stop.is_set(), 'Controller stopped after child checkpoint')
        self.status(domain,child_pid=None)

    def infer(self,domain,arm,epoch,adapter,gpu):
        for variant in ('C','A','B'):
            for split in ('validation','test'):
                command,directory=evaluation_args(self.out,domain,arm,epoch,variant,split,adapter)
                if not (directory/'COMPLETE').exists(): self.command(command,domain,f'{arm}_ep{epoch}_{variant}_{split}',gpu)
                seals(directory)
                metric=directory/'metrics'
                if not (metric/'COMPLETE').exists():
                    reference=self.out/'eval'/domain/'sft'/variant/'epoch0'/split
                    args=[str(PYTHON),'-B',str(ROOT/'scripts/evaluate_sidreasoner_tiger_prior.py'),'metrics',
                        '--evaluation',str(directory),'--labels',str(labels(domain,split)),'--out',str(metric),
                        '--reference-evaluation',str(directory if epoch==0 else reference)]
                    self.command(args,domain,f'metrics_{arm}_ep{epoch}_{variant}_{split}')
                seals(metric)
        self.report()

    def ood(self,domain,arm,epoch,adapter,gpu):
        for kind in ('rating','usersim'):
            directory=self.out/('ood_baseline' if epoch==0 else 'ood')
            if epoch: directory=directory/domain/arm/f'epoch{epoch}'
            directory=directory/kind
            if not (directory/'COMPLETE').exists():
                command=[str(PYTHON),'-B',str(ROOT/'scripts/evaluate_sidreasoner_tiger_prior_ood.py'),
                    '--model',str(MODEL),'--model-lock',str(MODEL_LOCK),'--adapter',str(adapter),'--out',str(directory),
                    '--domain',domain,'--arm',arm,'--epoch',str(epoch),'--kind',kind]
                if (directory/'run_config.json').exists(): command.append('--resume')
                self.command(command,domain,f'ood_{arm}_ep{epoch}_{kind}',gpu)
            seals(directory)
        self.report()

    def domain(self,domain):
        index,gpu=GPU_ASSIGNMENTS[domain]
        lockpath=ROOT/'logs/runs'/f'sidreasoner_prior_gpu{index}.lock'; lockpath.parent.mkdir(parents=True,exist_ok=True)
        with lockpath.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            while not self.stop.is_set():
                try: snapshot=probe_gpu(index,gpu); break
                except BlockingIOError as error:
                    self.status(domain,state='waiting_for_gpu',reason=str(error)); self.stop.wait(30)
            require(not self.stop.is_set(),'Stop while waiting for GPU')
            atomic_json(self.out/f'gpu_initial_{domain}.json',snapshot)
            for arm in ARMS:
                self.command(train_args(self.out,domain,arm,1,prepare=True),domain,'preflight_'+arm)
            self.infer(domain,'sft',0,SFT,gpu)
            for arm in ARMS:
                run=self.out/'train'/domain/arm
                for epoch in (1,2,3):
                    steps=math.ceil({'amazon_industrial':36259,'amazon_games':49133,'amazon_office':38924}[domain]/48)
                    checkpoint=run/'checkpoints'/f'step_{epoch*steps:08d}'
                    if not (checkpoint/'COMPLETE').exists():
                        # In particular, never choose a checkpoint based on OOD results.
                        probe_gpu(index,gpu)
                        self.command(train_args(self.out,domain,arm,epoch),domain,f'train_{arm}_epoch{epoch}',gpu)
                    from train_sidreasoner_tiger_prior import validate_checkpoint
                    validate_checkpoint(checkpoint,run,read(run/'run_config.json'))
                    if domain==DOMAINS[0] and arm==ARMS[0] and epoch==1:
                        self.ood(domain,'sft',0,SFT,gpu)
                    self.infer(domain,arm,epoch,checkpoint,gpu)
                    self.ood(domain,arm,epoch,checkpoint,gpu)
            self.status(domain,state='complete',stage='all_four_arms_and_all_epoch_evaluations_complete')

    def report(self, *, final=False):
        with _REPORT_LOCK:
            entries=[]; ood=[]
            for path in sorted((self.out/'eval').glob('*/*/*/epoch*/*/metrics/COMPLETE')):
                seals(path.parent); result=read(path.parent/'metrics.json')
                domain,arm,variant,epoch,split=path.relative_to(self.out/'eval').parts[:5]
                entries.append({'domain':domain,'arm':arm,'variant':variant,'epoch':int(epoch[5:]),'split':split,
                                'metrics':result,'path':str(path.parent)})
            for path in sorted((self.out/'ood').glob('*/*/epoch*/*/COMPLETE')):
                seals(path.parent); result=read(path.parent/'metrics.json')
                domain,arm,epoch,kind=path.relative_to(self.out/'ood').parts[:4]
                ood.append({'domain_trained':domain,'arm':arm,'epoch':int(epoch[5:]),'kind':kind,'metrics':result,'path':str(path.parent)})
            baseline={}
            for kind in ('rating','usersim'):
                path=self.out/'ood_baseline'/kind
                if (path/'COMPLETE').exists(): seals(path); baseline[kind]=read(path/'metrics.json')
            payload={'status':'complete' if final else 'interim','in_domain':entries,'ood':ood,'ood_sft_reference':baseline,
                'selection':'all fixed epoch results; primary C, hyperparameters fixed before OOD',
                'not_claimed':'No generalization gain before comparisons against uniform and tilt01; no hard model-wide KL bound.'}
            atomic_json(self.out/'comparison.json',payload)
            if final:
                from report_sidreasoner_tiger_prior_comparisons import build_comparisons
                atomic_json(self.out/'paired_comparisons.json',build_comparisons(self.out))
            text=['# TIGER 先验方案 B：SFT4375 起点四组对照', '',
                '三域各自训练；ABC 三轮课程和完整作者划分不变。新方案使用精确 KL 倾斜软目标 CE＋0.001 KL。',
                'soft 奖励：GT=1，负例=0.5×TIGER 候选归一化概率；ρ=0.7，τ=1。每个 epoch 固定报告七域外测评。', '',
                '## 全量自然 Top10，主结果 C 无排名提示', '',
                '| 域 | 方法 | epoch | split | N | R@5 | NDCG@5 | NDCG@10 |',
                '|---|---|---:|---|---:|---:|---:|---:|']
            for row in entries:
                if row['variant']!='C': continue
                r=row['metrics']['overall']; m=r['models']['decider']
                text.append(f"| {row['domain']} | {row['arm']} | {row['epoch']} | {row['split']} | {r['n_questions']} | {m['recall_at_5']:.4%} | {m['ndcg_at_5']:.6f} | {m['ndcg_at_10']:.6f} |")
            text+=['','## 七域外结果（固定历史均衡长历史测试集）','','| 训练域 | 方法 | epoch | 域外任务 | N | Acc | Macro-F1 | 期望 Pearson | 期望 Spearman |','|---|---|---:|---|---:|---:|---:|---:|---:|']
            def fmt(v): return '—' if v is None else f'{v:.4f}'
            for row in ood:
                for task,m in row['metrics']['tasks'].items():
                    text.append(f"| {row['domain_trained']} | {row['arm']} | {row['epoch']} | {task} | {m['n_questions']} | {m['accuracy']:.2%} | {m['macro_f1']:.4f} | {fmt(m.get('expected_pearson'))} | {fmt(m.get('expected_spearman'))} |")
            text+=['',payload['not_claimed'],'','完整各档 F1、校准、KL 与概率诊断见 comparison.json 和各阶段 metrics.json。',
                   '所有 epoch 均固定测评，不用域外测试集选择模型；历史测试集已在以往实验中多次查看，不是一次性的盲测新域。','']
            if final: text+=['域内按用户配对的置信区间、soft与其余对照的域外差值见 [paired_comparisons.json](paired_comparisons.json)。','']
            temporary=self.out/'report.md.tmp'; temporary.write_text('\n'.join(text)); temporary.replace(self.out/'report.md')

    def audit_expected(self):
        """A queue finishing is insufficient: bind every required full result leaf."""
        from train_sidreasoner_tiger_prior import validate_checkpoint
        evidence={}
        counts={'train_epoch_endpoints':0,'in_domain_inferences':0,'in_domain_metrics':0,'ood_inferences':0}
        for domain in DOMAINS:
            for arm in ('sft',*ARMS):
                epochs=(0,) if arm=='sft' else (1,2,3)
                if arm!='sft':
                    run=self.out/'train'/domain/arm; cfg=read(run/'run_config.json')
                    require(cfg['production_result_eligible'] is True,'Smoke model in final results')
                    for epoch in epochs:
                        path=run/'checkpoints'/f"step_{cfg['updates_per_epoch']*epoch:08d}"
                        validate_checkpoint(path,run,cfg)
                        evidence[str((path/'COMPLETE').relative_to(self.out))]=sha256_file(path/'COMPLETE')
                        counts['train_epoch_endpoints']+=1
                for epoch in epochs:
                    for variant in ('A','B','C'):
                        for split in ('validation','test'):
                            path=self.out/'eval'/domain/arm/variant/f'epoch{epoch}'/split
                            for directory,category in ((path,'in_domain_inferences'),(path/'metrics','in_domain_metrics')):
                                seals(directory)
                                evidence[str((directory/'COMPLETE').relative_to(self.out))]=sha256_file(directory/'COMPLETE')
                                counts[category]+=1
                    if arm!='sft':
                        for kind in ('rating','usersim'):
                            path=self.out/'ood'/domain/arm/f'epoch{epoch}'/kind
                            seals(path); evidence[str((path/'COMPLETE').relative_to(self.out))]=sha256_file(path/'COMPLETE')
                            counts['ood_inferences']+=1
        for kind in ('rating','usersim'):
            path=self.out/'ood_baseline'/kind; seals(path)
            evidence[str((path/'COMPLETE').relative_to(self.out))]=sha256_file(path/'COMPLETE'); counts['ood_inferences']+=1
        require(counts=={'train_epoch_endpoints':36,'in_domain_inferences':234,'in_domain_metrics':234,'ood_inferences':74},
                'Final expected stage coverage differs')
        atomic_json(self.out/'final_coverage.json',{'status':'PASS','counts':counts,'files_sha256':evidence})
        return evidence

    def run(self):
        with ExitStack() as stack:
            for name in ('tiger_gpu3_6_7.lock','kev_gpu0_7.lock','decider_gpu5_6.lock'):
                lock=stack.enter_context((ROOT/'logs/runs'/name).open('a')); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            errors=[]
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures={pool.submit(self.domain,d):d for d in DOMAINS}
                for future in as_completed(futures):
                    domain=futures[future]
                    try: future.result()
                    except BaseException as error:
                        self.status(domain,state='failed',error=repr(error)); errors.append((domain,repr(error)))
            self.report()
            if errors:
                state='stopped' if self.stop.is_set() else 'failed'
                with self.status_lock: self.state.update(state=state,time=now()); atomic_json(self.out/'status.json',self.state)
                atomic_json(self.out/('STOPPED.json' if self.stop.is_set() else 'FAILED.json'),{'time':now(),'errors':errors})
                raise RuntimeError(str(errors))
            leaf_evidence=self.audit_expected()
            self.report(final=True)
            evidence={str(self.out/name):sha256_file(self.out/name) for name in ('experiment_config.json','comparison.json','report.md','final_coverage.json','paired_comparisons.json')}
            from append_mixed_experiment_report import append_immutable_report
            append_immutable_report(self.out/'report.md','sidreasoner-tiger-prior-soft-20261018',
                'TIGER先验方案B：SFT4375起点四组消融',evidence,self.out/'report_append')
            atomic_json(self.out/'COMPLETE',{'status':'PASS','time':now(),
                'files_sha256':{**{Path(p).name:v for p,v in evidence.items()},**leaf_evidence}})
            for name in ('FAILED.json','STOPPED.json'):
                path=self.out/name
                if path.exists(): path.rename(path.with_name(name+'.superseded.'+str(time.time_ns())))
            with self.status_lock: self.state.update(state='complete',time=now()); atomic_json(self.out/'status.json',self.state)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',default=str(DEFAULT_OUT)); p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args(argv); out=Path(args.out).resolve(); out.mkdir(parents=True,exist_ok=True)
    with (out/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=prepare(out)
        if args.prepare_only: return
        if (out/'COMPLETE').exists():
            seals(out); Controller(out,config).audit_expected(); return
        controller=Controller(out,config)
        signal.signal(signal.SIGTERM,lambda *_:controller.stop.set()); signal.signal(signal.SIGINT,lambda *_:controller.stop.set())
        controller.run()


if __name__=='__main__': main()
