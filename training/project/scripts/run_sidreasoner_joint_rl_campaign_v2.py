#!/usr/bin/env python3
"""Durable four-GPU mixed-domain RL, fixed-epoch evaluation, and report queue."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('scripts', 'src', 'vendor/decider')]
from decider_usersim.runtime import atomic_json, sha256_file
import train_sidreasoner_joint_rl as training
import evaluate_sidreasoner_joint_rl as evaluation
import run_sidreasoner_tiger_prior_experiment as previous

PYTHON = ROOT / '.venv-decider/bin/python'
DEFAULT_OUT = ROOT / 'runs/sidreasoner_joint_rl4_20261021_v2'
DATA = ROOT / 'data/processed/sidreasoner_joint_rl_20261021'
ARCHIVE = ROOT / 'results/rl4_separate_archive_20261021'
PRIOR = ROOT / 'runs/sidreasoner_tiger_prior_soft_20261018'
MULTI = ROOT / 'runs/sidreasoner_multi_retriever_transfer_20261020'
LETTER = ROOT / 'runs/sidreasoner_letter_collision_v2_20261020'
SASREC = ROOT / 'runs/sidreasoner_sasrec_tiger_rl_transfer_20261020'
GPUS = {0: 'GPU-ba1db9b9-c9b5-3213-2682-11361fa407f9',
        **{i: u for i, u in previous.GPU_ASSIGNMENTS.values()}}
SCHEMA = 'sidreasoner_joint_rl_campaign_v1'


def read(path): return json.loads(Path(path).read_text())
def now(): return datetime.now().astimezone().isoformat(timespec='seconds')
def require(value, message):
    if not value: raise ValueError(message)


def environment(gpu=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
        PYTHONPATH=':'.join(str(ROOT / p) for p in ('scripts', 'src', 'vendor/decider')),
        OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false',
        NCCL_IB_DISABLE='1', NCCL_P2P_DISABLE='1',
        CUDA_VISIBLE_DEVICES=','.join(map(str, GPUS)) if gpu == 'all' else '' if gpu is None else str(gpu))
    for name in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT'):
        env.pop(name, None)
    return env


def training_args(out, epoch=1, *, smoke=False, updates=0, resume=False, prepare=False):
    args = [str(PYTHON), '-B', str(ROOT / 'scripts/train_sidreasoner_joint_rl.py'),
        '--model', str(previous.MODEL), '--model-lock', str(previous.MODEL_LOCK),
        '--init-adapter', str(previous.SFT), '--data', str(DATA), '--out', str(out),
        '--stop-after-epoch', str(epoch)]
    if smoke: args += ['--smoke', '--stop-after-updates', str(updates)]
    if resume: args += ['--resume', 'latest']
    if prepare: args.append('--prepare-only')
    return args


def torchrun_args(args):
    return [str(PYTHON), '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
            '--nproc-per-node=4', *args[2:]]


def location(out, stage):
    epoch = stage['epoch']
    if stage['protocol'] == 'ood': return Path(out) / 'ood' / f'epoch{epoch}' / stage['kind']
    path = Path(out) / 'eval' / f'epoch{epoch}' / stage['protocol']
    if stage['protocol'] == 'exact_item': path /= stage['retriever']
    return path / stage['domain'] / stage['variant'] / stage['split']


def native_and_labels(stage):
    domain, variant, split = (stage[k] for k in ('domain', 'variant', 'split'))
    if stage['protocol'] == 'tiger_sid':
        return previous.DATA / 'eval' / variant / split / domain, previous.labels(domain, split)
    model = stage['retriever']
    root = SASREC if model == 'sasrec' else LETTER if model == 'letter' else MULTI
    middle = Path(domain) if model == 'sasrec' else Path(model) / domain
    return root / 'native' / middle / variant / split, root / 'labels' / middle / variant / split


def runtime_sources():
    return {**evaluation.source_identity(),
        'scripts/run_sidreasoner_joint_rl_campaign_v2.py': sha256_file(Path(__file__)),
        'scripts/handoff_sidreasoner_joint_rl_v2.py': sha256_file(ROOT / 'scripts/handoff_sidreasoner_joint_rl_v2.py')}


def prepare(out):
    out = Path(out).resolve()
    require(read(ARCHIVE / 'COMPLETE')['status'] == 'PASS', 'Historical RL4 metrics must be archived first')
    from decider_usersim.sidreasoner_joint_rl_data import check_data
    check_data(DATA, full_hashes=False)
    inputs = {}
    for stage in evaluation.stage_plan():
        if stage['protocol'] == 'ood': continue
        for directory in native_and_labels(stage):
            inputs[str(directory)] = {name: sha256_file(directory / name) for name in ('manifest.json', 'COMPLETE')}
        if stage['protocol'] == 'tiger_sid':
            ref = PRIOR / 'eval' / stage['domain'] / 'sft' / stage['variant'] / 'epoch0' / stage['split']
            inputs[str(ref)] = {'COMPLETE': sha256_file(ref / 'COMPLETE')}
    for path in evaluation.ood.CACHE_PATHS.values():
        inputs[str(path)] = {name: sha256_file(path / name) for name in ('manifest.json', 'COMPLETE')}
    for path in (ARCHIVE, DATA):
        inputs[str(path)] = {name: sha256_file(path / name) for name in ('manifest.json', 'COMPLETE')}
    cfg = {'schema': SCHEMA, 'out': str(out), 'time_recipe': 'fixed_before_joint_training',
        'sources_sha256': runtime_sources(), 'inputs': inputs,
        'physical_gpus': GPUS, 'training_domains': list(training.DOMAINS),
        'domain_train_counts': training.parent.COUNTS, 'n_train': training.N_TRAIN,
        'epochs': 4, 'global_batch': 48, 'updates_per_epoch': 2590, 'total_updates': 10360,
        'init_and_reference': str(previous.SFT), 'model': str(previous.MODEL),
        'curriculum': training.SCHEDULE, 'objective': 'original scheme B tiltsoft',
        'rho': .7, 'reward_scale': .5, 'extra_kl': .001,
        'data': str(DATA), 'historical_archive': str(ARCHIVE),
        'inference_stages': evaluation.stage_plan(), 'n_inference_stages': 140,
        'selection': 'all four fixed epoch endpoints; no validation/test-based selection',
        'prior_ablation': 'checkpointed and paused; retain its controller, sources, inputs and all results',
        'report_anchor': 'sidreasoner-joint-rl4-20261021'}
    # JSON roundtrip gives the GPU map stable string keys on subsequent loads.
    cfg = json.loads(json.dumps(cfg))
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'experiment_config.json'
    if path.exists(): require(read(path) == cfg, 'Immutable joint experiment configuration changed')
    else:
        atomic_json(path, cfg)
        for name in cfg['sources_sha256']:
            target = out / 'provenance' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / name).read_bytes())
    atomic_json(out / 'PREPARED.json', {'status': 'PASS', 'time': now(),
        'config_sha256': sha256_file(path), 'gpu_started': False})
    return cfg


def verify(cfg):
    require(cfg == read(Path(cfg['out']) / 'experiment_config.json'), 'Joint campaign configuration changed')
    require(runtime_sources() == cfg['sources_sha256'], 'Frozen joint runtime source changed')
    for directory, files in cfg['inputs'].items():
        for name, expected in files.items():
            require(sha256_file(Path(directory) / name) == expected, 'Frozen joint input changed: ' + directory + '/' + name)


class Controller:
    def __init__(self, cfg):
        self.cfg, self.out = cfg, Path(cfg['out'])
        self.stop = threading.Event()
        self.lock = threading.RLock()
        self.children = {}
        self.gpus = queue.Queue()
        for gpu in GPUS: self.gpus.put(gpu)
        self.state = {'schema': SCHEMA + '_status', 'pid': os.getpid(), 'state': 'starting',
                      'epoch': 0, 'stages_completed': 0, 'stages_total': 140, 'active': {}}

    def status(self, **fields):
        with self.lock:
            self.state.update(fields, time=now())
            atomic_json(self.out / 'status.json', self.state)

    def probe(self, gpu):
        if self.stop.is_set(): raise InterruptedError('Joint campaign stopped')
        previous.probe_gpu(gpu, GPUS[gpu]) if gpu in (3, 6, 7) else self.probe_zero()

    def probe_zero(self):
        # A single, exactly identified snap desktop helper is permitted on GPU0.
        # No /proc/exe access and no signals to this or any foreign process.
        text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu',
                                        '--format=csv,noheader,nounits'], text=True)
        row = next([v.strip() for v in line.split(',')] for line in text.splitlines() if line.split(',')[0].strip() == '0')
        require(row[1] == GPUS[0], 'GPU0 identity changed')
        try:
            total_memory, utilization = float(row[2]), float(row[3])
            if not (0 <= total_memory < 128 and 0 <= utilization <= 5):
                raise BlockingIOError('GPU is occupied: 0')
            apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                                            '--format=csv,noheader,nounits'], text=True)
            selected = [[v.strip() for v in line.split(',')] for line in apps.splitlines()
                        if line.strip() and line.split(',')[0].strip() == GPUS[0]]
            if not selected:
                return
            if len(selected) != 1 or len(selected[0]) != 3:
                raise BlockingIOError('GPU0 has an unapproved compute process')
            app = selected[0]
            if int(app[1]) != 251798 or not 0 <= float(app[2]) <= 32:
                raise BlockingIOError('GPU0 compute process is not the approved small desktop helper')
            proc = Path('/proc/251798')
            owner_uid = proc.stat().st_uid
            fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
            command = (proc / 'cmdline').read_bytes().split(b'\0')
            if command and command[-1] == b'':
                command.pop()
            argv = [part.decode() for part in command]
            if (owner_uid != 1024 or int(fields[19]) != 723542489 or fields[0] == 'Z'
                    or argv != ['/snap/snapd-desktop-integration/391/usr/bin/snapd-desktop-integration']):
                raise BlockingIOError('GPU0 desktop process identity differs')
        except (OSError, ValueError, IndexError, UnicodeError) as error:
            raise BlockingIOError('GPU0 is not provably free apart from the approved desktop helper') from error

    def wait_free(self, gpus):
        while True:
            try:
                for gpu in gpus: self.probe(gpu)
                return
            except BlockingIOError as error:
                self.status(waiting_for_gpu=str(error))
                if self.stop.wait(10): raise InterruptedError('Stopped while waiting for GPU')

    def command(self, command, name, gpu=None):
        require(not self.stop.is_set(), 'Joint controller stop requested')
        logfile = self.out / 'logs' / (name + '.log')
        logfile.parent.mkdir(parents=True, exist_ok=True)
        with logfile.open('a') as stream:
            child = subprocess.Popen(command, cwd=ROOT, env=environment(gpu), stdout=stream,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            with self.lock:
                self.children[child.pid] = child
                self.state['active'][name] = {'pid': child.pid, 'gpu': gpu, 'log': str(logfile), 'command': command}
                self.status()
            sent = False
            while child.poll() is None:
                if self.stop.is_set() and not sent:
                    # torchrun is in its own session; the group contains only this command's owned ranks.
                    os.killpg(child.pid, signal.SIGTERM)
                    sent = True
                time.sleep(1)
            with self.lock:
                self.children.pop(child.pid, None)
                self.state['active'].pop(name, None)
                self.status()
            require(child.returncode == 0, f'{name} exited {child.returncode}; see {logfile}')
            if self.stop.is_set(): raise InterruptedError('Joint campaign stopped after child completion')

    def smoke(self):
        path = self.out / 'smoke'
        marker = self.out / 'GPU_SMOKE.json'
        if marker.exists():
            require(read(marker)['status'] == 'PASS', 'Previous smoke was not accepted')
            return
        self.status(state='smoke', stage='four_rank_training_and_resume')
        self.wait_free(GPUS)
        resume = (path / 'run_config.json').exists()
        if not resume:
            self.command(torchrun_args(training_args(path, smoke=True, updates=2)), 'smoke_first2', 'all')
        proof = training.verify_joint_adapter(Path((path / 'latest_checkpoint.txt').read_text().strip()), require_production=False)
        if proof['progress']['update'] < 2:
            self.wait_free(GPUS)
            self.command(torchrun_args(training_args(path, smoke=True, updates=2, resume=True)), 'smoke_complete_first2', 'all')
            proof = training.verify_joint_adapter(Path((path / 'latest_checkpoint.txt').read_text().strip()), require_production=False)
        require(proof['progress']['update'] in (2, 4) and proof['config']['smoke'], 'Unexpected four-rank smoke cursor')
        if proof['progress']['update'] == 2:
            self.wait_free(GPUS)
            self.command(torchrun_args(training_args(path, smoke=True, updates=4, resume=True)), 'smoke_resume_to4', 'all')
        final = Path((path / 'latest_checkpoint.txt').read_text().strip())
        proof = training.verify_joint_adapter(final, require_production=False)
        require(proof['progress']['update'] == 4 and proof['progress']['questions_seen'] == 192,
                'Four-rank smoke did not commit four exact global batches')
        names = []
        for rank in range(4):
            for name in (f'initialization_rank{rank}_step00000000.json',
                         f'resume_rank{rank}_step00000002.json', f'first_backward_rank{rank}.json', f'reference_rank{rank}.json'):
                require(read(path / name)['status'] == 'PASS', 'Missing real rank loading/backward/resume proof')
                names.append(name)
        require(proof['adapter_sha256'] != training.parent.INIT_PINS['adapter_model.safetensors'],
                'Smoke did not change the trainable adapter')
        atomic_json(marker, {'status': 'PASS', 'time': now(), 'world_size': 4, 'progress': proof['progress'],
            'checkpoint': str(final), 'source_sha256': self.cfg['sources_sha256'],
            'evidence_sha256': {name: sha256_file(path / name) for name in names},
            'production_weights_reused': False})

    def train(self, epoch):
        run = self.out / 'train'
        path = run / 'checkpoints' / f'step_{epoch * 2590:08d}'
        if path.exists():
            training.verify_joint_adapter(path, epoch)
            return path
        verify(self.cfg)
        self.status(state='training', epoch=epoch, stage='joint_four_gpu_ddp')
        self.wait_free(GPUS)
        self.command(torchrun_args(training_args(run, epoch, resume=(run / 'run_config.json').exists())), f'train_epoch{epoch}', 'all')
        training.verify_joint_adapter(path, epoch)
        return path

    def evaluate_one(self, stage, adapter):
        gpu = self.gpus.get()
        try:
            out = location(self.out, stage)
            name = str(out.relative_to(self.out)).replace('/', '_')
            if not (out / 'COMPLETE').exists():
                self.wait_free((gpu,))
                cmd = [str(PYTHON), '-B', str(ROOT / 'scripts/evaluate_sidreasoner_joint_rl.py'),
                    'ood' if stage['protocol'] == 'ood' else 'infer',
                    '--model', str(previous.MODEL), '--model-lock', str(previous.MODEL_LOCK),
                    '--adapter', str(adapter), '--epoch', str(stage['epoch']), '--out', str(out), '--device', str(gpu)]
                if stage['protocol'] == 'ood': cmd += ['--kind', stage['kind']]
                else:
                    native, labels = native_and_labels(stage)
                    cmd += ['--data', str(native), '--domain', stage['domain'], '--variant', stage['variant'], '--protocol', stage['protocol']]
                    if stage['protocol'] == 'exact_item': cmd += ['--retriever', stage['retriever']]
                if (out / 'run_config.json').exists(): cmd.append('--resume')
                self.command(cmd, name, gpu)
            if stage['protocol'] == 'ood':
                observed, _ = evaluation.audit_ood(out)
                require(observed['kind'] == stage['kind'], 'Resumed OOD result is another cohort')
            else:
                observed, _ = evaluation.audit_evaluation(out)
                native, labels = native_and_labels(stage)
                require(observed['protocol'] == stage['protocol']
                    and observed['evaluation_domain'] == stage['domain']
                    and observed['rank_hint_variant'] == stage['variant']
                    and observed['split'] == stage['split']
                    and observed.get('retriever') == stage.get('retriever')
                    and Path(observed['data']).resolve() == native.resolve(),
                    'Resumed inference does not belong to the requested stage/cache')
                metrics = out / 'metrics'
                if not (metrics / 'COMPLETE').exists():
                    if metrics.exists():
                        metrics.rename(metrics.with_name('.metrics.interrupted.' + str(time.time_ns())))
                    native, labels = native_and_labels(stage)
                    cmd = [str(PYTHON), '-B', str(ROOT / 'scripts/evaluate_sidreasoner_joint_rl.py'), 'metrics',
                           '--evaluation', str(out), '--labels', str(labels), '--out', str(metrics)]
                    if stage['protocol'] == 'tiger_sid':
                        ref = PRIOR / 'eval' / stage['domain'] / 'sft' / stage['variant'] / 'epoch0' / stage['split']
                        cmd += ['--reference-evaluation', str(ref)]
                    self.command(cmd, name + '_metrics')
                previous.seals(metrics)
                measured = read(metrics / 'metrics.json')
                require(measured['evaluation_complete_sha256'] == sha256_file(out / 'COMPLETE')
                    and measured['labels_manifest_sha256'] == sha256_file(labels / 'manifest.json')
                    and measured['epoch'] == stage['epoch'], 'Resumed metrics bind another inference or labels')
            require(observed['epoch'] == stage['epoch']
                and Path(observed['adapter']['path']).resolve() == Path(adapter).resolve(),
                'Resumed inference belongs to another checkpoint/epoch')
            with self.lock:
                self.state['stages_completed'] += 1
                self.status(last_complete=stage)
            return stage
        finally:
            self.gpus.put(gpu)

    def report(self, epoch, *, final=False):
        results, evidence = [], {}
        for stage in self.cfg['inference_stages']:
            if stage['epoch'] > epoch: continue
            out = location(self.out, stage)
            metric = out / ('metrics.json' if stage['protocol'] == 'ood' else 'metrics/metrics.json')
            marker = out / ('COMPLETE' if stage['protocol'] == 'ood' else 'metrics/COMPLETE')
            if marker.exists():
                results.append({'stage': stage, 'path': str(metric), 'metrics': read(metric)})
                evidence[str(marker)] = sha256_file(marker)
        payload = {'status': 'complete' if final else 'interim',
            'epoch': epoch, 'n_stages': len(results), 'n_planned': 140, 'results': results,
            'selection': self.cfg['selection'], 'historical_reference_archive': str(ARCHIVE)}
        lines = ['# 三域混合训练：四轮方案 B RL', '',
            '从共同 SFT4375 重新开始，一个共享 LoRA 模型；三域全部124,316条/轮，无额外域重采样。',
            '前三轮ABC比例80/10/10、40/30/30、0/30/70，第四轮全C；soft方案B rho=.7、lambda=.5、KL=.001。',
            '每轮固定checkpoint都测三域TIGER A/B/C和七个域外测试集；第4轮另测五种召回器的自然Top10。',
            '原始各域独立RL4完整指标与预测证据见 '+str(ARCHIVE)+'/report.md。', '',
            '| epoch | protocol | 域/召回器 | 模式 | split | N | R@5 | NDCG@5 | NDCG@10 |',
            '|---:|---|---|---|---|---:|---:|---:|---:|']
        for entry in results:
            s, m = entry['stage'], entry['metrics']
            if s['protocol'] == 'ood': continue
            model = m['overall']['models']['decider']
            lines.append(f"| {s['epoch']} | {s['protocol']} | {s['domain']}/{s.get('retriever','TIGER')} | {s['variant']} | {s['split']} | {m['n_questions']} | {model['recall_at_5']:.4%} | {model['ndcg_at_5']:.6f} | {model['ndcg_at_10']:.6f} |")
        lines += ['', '| epoch | 域外任务 | N | Acc | Macro-F1 | 期望Pearson | 期望Spearman |',
                  '|---:|---|---:|---:|---:|---:|---:|']
        for entry in results:
            s, m = entry['stage'], entry['metrics']
            if s['protocol'] != 'ood': continue
            for name, task in m['tasks'].items():
                lines.append(f"| {s['epoch']} | {name} | {task['n_questions']} | {task['accuracy']:.4%} | {task['macro_f1']:.6f} | {task.get('expected_pearson')} | {task.get('expected_spearman')} |")
        lines += ['', '多任务F1按任务等权；相关系数只在单个有序任务内计算。保留完整per-class、混淆矩阵、校准、置信区间等原始metrics JSON。',
                  '历史域外测试已被多次查看；本实验全部固定epoch公开，未按测试效果挑选checkpoint。', '']
        snapshot = self.out / 'reports' / f'epoch{epoch}'
        snapshot.mkdir(parents=True, exist_ok=True)
        path = snapshot / 'report.md'
        body = '\n'.join(lines)
        if (snapshot / 'COMPLETE').exists():
            previous.seals(snapshot)
            require(read(snapshot / 'comparison.json') == payload and path.read_text() == body,
                    'A fixed-epoch report changed on resume')
        else:
            atomic_json(snapshot / 'comparison.json', payload)
            path.write_text(body)
            atomic_json(snapshot / 'COMPLETE', {'status': 'PASS', 'epoch': epoch,
                'files_sha256': {n: sha256_file(snapshot / n) for n in ('comparison.json', 'report.md')}})
        latest = self.out / 'comparison.json'
        if not latest.exists() or read(latest)['epoch'] <= epoch:
            atomic_json(latest, payload)
            temp = self.out / 'report.md.tmp'
            temp.write_text(body)
            temp.replace(self.out / 'report.md')
        from append_mixed_experiment_report import append_immutable_report
        append_immutable_report(path, self.cfg['report_anchor'] + f'-epoch{epoch}',
            f'三域混合RL：第{epoch}轮完整测评',
            {str(path): sha256_file(path), str(snapshot / 'comparison.json'): sha256_file(snapshot / 'comparison.json'),
             str(self.out / 'experiment_config.json'): sha256_file(self.out / 'experiment_config.json'), **evidence},
            self.out / 'report_append' / f'epoch{epoch}')
        if final:
            require(len(results) == 140, 'Joint final report is missing planned stages')
            atomic_json(self.out / 'COMPLETE', {'status': 'PASS', 'time': now(), 'n_stages': 140,
                'files_sha256': {n: sha256_file(self.out / n) for n in ('experiment_config.json', 'comparison.json', 'report.md')},
                'evaluation_markers_sha256': evidence})

    def run(self):
        verify(self.cfg)
        self.smoke()
        for epoch in (1, 2, 3, 4):
            adapter = self.train(epoch)
            self.status(state='evaluating', epoch=epoch, stage='fixed_epoch_full_evaluation')
            stages = [s for s in self.cfg['inference_stages'] if s['epoch'] == epoch]
            stages.sort(key=lambda s: s['protocol'] != 'ood')
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(self.evaluate_one, s, adapter) for s in stages]
                for future in as_completed(futures): future.result()
            self.report(epoch, final=epoch == 4)
        self.status(state='complete', stage='all_four_epochs_and_140_evaluation_stages_complete')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default=str(DEFAULT_OUT))
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args(argv)
    if args.prepare_only:
        prepare(args.out)
        return
    out = Path(args.out).resolve()
    cfg = read(out / 'experiment_config.json')
    require(cfg['out'] == str(out), 'Campaign output identity changed')
    with ExitStack() as stack:
        names = [out / 'controller.lock', *(ROOT / 'logs/runs' / f'sidreasoner_prior_gpu{gpu}.lock' for gpu in GPUS),
                 *(ROOT / 'logs/runs' / name for name in ('tiger_gpu3_6_7.lock', 'kev_gpu0_7.lock', 'decider_gpu5_6.lock'))]
        for path in names:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context(path.open('a'))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        controller = Controller(cfg)
        signal.signal(signal.SIGTERM, lambda *_: controller.stop.set())
        signal.signal(signal.SIGINT, lambda *_: controller.stop.set())
        atomic_json(out / 'controller_launch.json', {'status': 'started', 'time': now(), 'pid': os.getpid(),
            'uid': os.getuid(), 'start_ticks': Path(f'/proc/{os.getpid()}/stat').read_text().split()[21],
            'entrypoint': str(Path(__file__).resolve()), 'out': str(out),
            'config_sha256': sha256_file(out / 'experiment_config.json')})
        try:
            controller.run()
        except BaseException as error:
            controller.status(state='stopped' if controller.stop.is_set() else 'failed', error=repr(error))
            raise


if __name__ == '__main__': main()
