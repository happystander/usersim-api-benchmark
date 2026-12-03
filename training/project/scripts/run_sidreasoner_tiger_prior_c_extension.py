#!/usr/bin/env python3
"""Insert one all-C continuation epoch after each sealed soft epoch-three result.

The original four-arm experiment remains immutable. Its existing checkpoint and
evaluation loop is inherited; this separate revision inserts a sidecar stage
only after a domain's complete third-epoch in-domain and seven-domain evaluation.
The following original ablations then continue from their original SFT starts.
"""
from __future__ import annotations

import argparse
import fcntl
import math
import os
from pathlib import Path
import signal
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('scripts', 'src', 'vendor/decider')]
import resume_sidreasoner_tiger_prior_experiment as recovery

base = recovery.base
DEFAULT_OUT = ROOT / 'runs/sidreasoner_tiger_prior_c_extension_20261019'
DATA = ROOT / 'data/processed/sidreasoner_tiger_prior_c_extension_20261019'
COUNTS = {'amazon_industrial': 36259, 'amazon_games': 49133, 'amazon_office': 38924}
SCHEMA = 'sidreasoner_tiger_prior_c_extension_campaign_v1'
_EXTENSION_REPORT_LOCK = threading.RLock()


def parent_checkpoint(parent, domain):
    steps = math.ceil(COUNTS[domain] / 48)
    return Path(parent) / 'train' / domain / 'tiltsoft/checkpoints' / f'step_{3 * steps:08d}'


def runtime_sources():
    import train_sidreasoner_tiger_prior_c_extension as trainer
    import evaluate_sidreasoner_tiger_prior_c_extension as evaluation
    import evaluate_sidreasoner_tiger_prior_c_extension_ood as ood
    import build_sidreasoner_tiger_prior_c_extension_data as data
    return sorted(set((*base.runtime_sources(), *trainer.SOURCES, *evaluation.SOURCES,
                       *ood.SOURCES, *data.SOURCES,
                       'scripts/resume_sidreasoner_tiger_prior_experiment.py',
                       'scripts/handoff_sidreasoner_tiger_prior_c_extension.py',
                       'scripts/run_sidreasoner_tiger_prior_c_extension.py')))


def prepare_extension(parent, out):
    parent, out = Path(parent).resolve(), Path(out).resolve()
    config = base.read(parent / 'experiment_config.json')
    recovery.verify_recovery(parent, config)
    base.require(out != parent and not out.is_relative_to(parent), 'Extension must have a separate output')
    inputs = {}
    for domain, count in COUNTS.items():
        path = DATA / 'train' / domain / 'epoch4'
        base.seals(path)
        manifest = base.read(path / 'manifest.json')
        base.require(manifest.get('n_questions') == count and manifest.get('domain') == domain,
                     'Extension requires the full unchanged author training split')
        base.require(manifest.get('mode_counts') == {'A': 0, 'B': 0, 'C': count},
                     'Extension training must be entirely C')
        base.require(manifest.get('curriculum_epoch') == 4, 'Extension data must explicitly identify epoch four')
        inputs[str(path)] = {name: base.sha256_file(path / name) for name in ('manifest.json', 'COMPLETE')}
    proof_names = ['data_audit.json', *(f'proofs/{domain}.json' for domain in COUNTS)]
    inputs[str(DATA)] = {name: base.sha256_file(DATA / name) for name in proof_names}
    sources = {name: base.sha256_file(ROOT / name) for name in runtime_sources()}
    expected = {
        'schema': SCHEMA, 'out': str(out), 'parent_out': str(parent),
        'parent_config_sha256': base.sha256_file(parent / 'experiment_config.json'),
        'parent_recovery_manifest_sha256': base.sha256_file(recovery.manifest_path(parent)),
        'source_sha256': sources, 'inputs': inputs,
        'domains': {d: {'n_train': n, 'parent_epoch': 3, 'cumulative_epoch': 4,
                       'parent_checkpoint': str(parent_checkpoint(parent, d)),
                       'data': str(DATA / 'train' / d / 'epoch4'),
                       'additional_updates': math.ceil(n / 48),
                       'physical_gpu': base.GPU_ASSIGNMENTS[d][0],
                       'gpu_uuid': base.GPU_ASSIGNMENTS[d][1]} for d, n in COUNTS.items()},
        'training': {'additional_epochs': 1, 'rank_hint_mode': 'C',
                     'policy_initialization': 'same-domain tiltsoft complete epoch3',
                     'reference_adapter': str(base.SFT), 'reference_reset': False,
                     'optimizer': 'carry parent AdamW moments and RNG; restart LR schedule only',
                     'lr': 1e-6, 'warmup': 50, 'schedule': 'new one-epoch cosine',
                     'global_batch': 48, 'micro_max_rows': 12, 'micro_max_tokens': 24576,
                     'arm': 'tiltsoft', 'rho': .7, 'reward_scale': .5,
                     'tiger_temperature': 1., 'extra_kl': .001,
                     'sample_weighting': {'natural': 1., 'injected': .1,
                                          'normalization': 'sum_weights_per_global_optimizer_batch'}},
        'insertion': 'after same-domain original soft epoch3 complete seven-OOD evaluation; before original next arm',
        'evaluation': 'full unchanged A/B/C validation+test; primary C; same seven historical OOD cohorts',
        'original_experiment': 'all original four-arm stages and expected coverage preserved',
        'report_anchor': 'sidreasoner-tiger-prior-c-extension-20261019',
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'experiment_config.json'
    with (out / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            base.require(base.read(path) == expected, 'Immutable extension preparation changed')
        else:
            base.atomic_json(path, expected)
            for name in sources:
                target = out / 'provenance' / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((ROOT / name).read_bytes())
        base.atomic_json(out / 'PREPARED.json', {'status': 'PASS', 'time': base.now(),
                         'config_sha256': base.sha256_file(path), 'cuda_loaded': False})
    return expected


def verify_extension(config):
    out, parent = Path(config['out']), Path(config['parent_out'])
    base.require(config.get('schema') == SCHEMA and base.read(out / 'experiment_config.json') == config,
                 'Extension configuration changed')
    base.require(base.sha256_file(parent / 'experiment_config.json') == config['parent_config_sha256'],
                 'Original parent experiment configuration changed')
    base.require(base.sha256_file(recovery.manifest_path(parent)) == config['parent_recovery_manifest_sha256'],
                 'Original recovery manifest changed')
    base.verify_frozen(config)
    for name, expected in config['source_sha256'].items():
        base.require(base.sha256_file(out / 'provenance' / name) == expected,
                     'Extension source snapshot changed: ' + name)


def training_args(config, domain, *, prepare=False, smoke=False, resume=False):
    out = Path(config['out']) / ('smoke' if smoke else 'train') / domain / 'tiltsoft'
    args = [str(base.PYTHON), '-B', str(ROOT / 'scripts/train_sidreasoner_tiger_prior_c_extension.py'),
            '--model', str(base.MODEL), '--model-lock', str(base.MODEL_LOCK),
            '--parent-checkpoint', config['domains'][domain]['parent_checkpoint'],
            '--reference-adapter', str(base.SFT), '--data', config['domains'][domain]['data'],
            '--out', str(out), '--domain', domain, '--arm', 'tiltsoft',
            '--rho', '.7', '--reward-scale', '.5', '--tiger-temperature', '1',
            '--extra-kl', '.001', '--micro-max-rows', '12', '--micro-max-tokens', '24576']
    if smoke:
        args += ['--max-updates', '2']
    if prepare:
        args.append('--prepare-only')
    elif resume or (out / 'run_config.json').exists():
        args += ['--resume', 'latest']
    return args, out


def evaluation_args(config, domain, variant, split, adapter, *, prepare=False):
    directory = Path(config['out']) / 'eval' / domain / 'tiltsoft' / variant / 'epoch4' / split
    args = [str(base.PYTHON), '-B', str(ROOT / 'scripts/evaluate_sidreasoner_tiger_prior_c_extension.py'), 'evaluate',
            '--model', str(base.MODEL), '--model-lock', str(base.MODEL_LOCK), '--adapter', str(adapter),
            '--data', str(base.DATA / 'eval' / variant / split / domain), '--out', str(directory),
            '--domain', domain, '--arm', 'tiltsoft', '--epoch', '4', '--variant', variant,
            '--device', str(base.GPU_ASSIGNMENTS[domain][0]),
            '--micro-max-rows', '12', '--micro-max-tokens', '32768']
    if prepare:
        args.append('--prepare-only')
    elif (directory / 'run_config.json').exists():
        args.append('--resume')
    return args, directory


def domain_evidence_paths(config, domain):
    root = Path(config['out'])
    steps = config['domains'][domain]['additional_updates']
    paths = [root / 'train' / domain / 'tiltsoft/checkpoints' / f'step_{steps:08d}' / 'COMPLETE']
    for variant in ('C', 'A', 'B'):
        for split in ('validation', 'test'):
            directory = root / 'eval' / domain / 'tiltsoft' / variant / 'epoch4' / split
            paths.extend((directory / 'COMPLETE', directory / 'metrics/COMPLETE'))
    paths.extend(root / 'ood' / domain / 'tiltsoft/epoch4' / kind / 'COMPLETE'
                 for kind in ('rating', 'usersim'))
    return paths


def audit_domain_completion(config, domain):
    from train_sidreasoner_tiger_prior_c_extension import validate_checkpoint
    root = Path(config['out'])
    path = root / 'domains' / domain / 'COMPLETE'
    marker = base.read(path)
    expected = {str(p.relative_to(root)) for p in domain_evidence_paths(config, domain)}
    evidence = marker.get('evidence_files_sha256', {})
    base.require(marker.get('status') == 'PASS' and marker.get('domain') == domain
                 and marker.get('schema') == 'sidreasoner_tiger_prior_c_extension_domain_complete_v1'
                 and marker.get('config_sha256') == base.sha256_file(root / 'experiment_config.json')
                 and set(evidence) == expected, 'Extension domain completion identity or coverage differs')
    run = root / 'train' / domain / 'tiltsoft'
    checkpoint = run / 'checkpoints' / f"step_{config['domains'][domain]['additional_updates']:08d}"
    validate_checkpoint(checkpoint, run, base.read(run / 'run_config.json'))
    for name, digest in evidence.items():
        leaf = (root / name).resolve()
        base.require(leaf.is_relative_to(root.resolve()) and base.sha256_file(leaf) == digest,
                     'Extension domain result changed: ' + name)
        # A checkpoint seal is validated by the trainer; all inference/metric
        # leaves have ordinary PASS seals, including their result payloads.
        if '/checkpoints/' not in name:
            base.seals(leaf.parent)
    return marker


class CExtensionController(recovery.RecoveryController):
    def __init__(self, parent, parent_config, extension_config):
        self.extension_config = extension_config
        verify_extension(extension_config)
        super().__init__(parent, parent_config)
        self.extension_out = Path(extension_config['out'])
        self.extension_state = {'schema': 'sidreasoner_tiger_prior_c_extension_status_v1',
                                'pid': os.getpid(), 'state': 'running',
                                'domains': {d: {'state': 'waiting_for_parent_soft_epoch3'} for d in base.DOMAINS}}
        self.extension_state_lock = threading.RLock()
        self.state['c_extension_out'] = str(self.extension_out)
        for domain in base.DOMAINS:
            if (self.extension_out / 'domains' / domain / 'COMPLETE').exists():
                audit_domain_completion(extension_config, domain)
                self.extension_state['domains'][domain] = {'state': 'complete',
                    'stage': 'epoch4_all_C_and_all_evaluations_complete'}
        self.extension_status(base.DOMAINS[0], **self.extension_state['domains'][base.DOMAINS[0]])

    def verify_sources(self):
        super().verify_sources()
        verify_extension(self.extension_config)

    def extension_status(self, domain, **fields):
        with self.extension_state_lock:
            self.extension_state['domains'][domain].update(fields)
            self.extension_state['time'] = base.now()
            complete = all(v['state'] == 'complete' for v in self.extension_state['domains'].values())
            failed = any(v['state'] == 'failed' for v in self.extension_state['domains'].values())
            self.extension_state['state'] = 'failed' if failed else 'complete' if complete else 'running'
            base.atomic_json(self.extension_out / 'status.json', self.extension_state)

    def ood(self, domain, arm, epoch, adapter, gpu):
        super().ood(domain, arm, epoch, adapter, gpu)
        if arm == 'tiltsoft' and epoch == 3:
            try:
                self.extension(domain, adapter, gpu)
            except BaseException as error:
                self.extension_status(domain, state='failed', error=repr(error))
                raise

    def extension(self, domain, adapter, gpu):
        from train_sidreasoner_tiger_prior_c_extension import validate_parent_checkpoint, validate_checkpoint
        self.verify_sources()
        expected = parent_checkpoint(self.out, domain).resolve()
        base.require(Path(adapter).resolve() == expected, 'Wrong parent continuation checkpoint')
        validate_parent_checkpoint(expected, domain, reference_adapter=base.SFT)
        for kind in ('rating', 'usersim'):
            base.seals(self.out / 'ood' / domain / 'tiltsoft/epoch3' / kind)
        if (self.extension_out / 'domains' / domain / 'COMPLETE').exists():
            audit_domain_completion(self.extension_config, domain)
            self.extension_status(domain, state='complete', stage='epoch4_all_C_and_all_evaluations_complete')
            self.extension_report()
            return
        self.extension_status(domain, state='preparing', stage='validate_epoch3_and_all_C_data')
        args, run = training_args(self.extension_config, domain, prepare=True)
        self.command(args, domain, 'c_extension_preflight')
        # A real two-update gradient/optimizer-carry smoke is isolated from the
        # production run. Reopening it verifies optimizer/scheduler/RNG replay.
        args, smoke = training_args(self.extension_config, domain, smoke=True)
        if not (smoke / 'SMOKE_FINISHED.json').exists():
            self.extension_status(domain, state='smoke', stage='two_real_updates')
            self.command(args, domain, 'c_extension_smoke', gpu)
        args, _ = training_args(self.extension_config, domain, smoke=True, resume=True)
        self.command(args, domain, 'c_extension_smoke_resume', gpu)
        proof = smoke / 'resume_proof_step_00000002.json'
        base.require(proof.is_file() and base.read(proof).get('status') == 'PASS',
                     'Extension GPU smoke exact state restoration missing')
        checkpoint = run / 'checkpoints' / f"step_{self.extension_config['domains'][domain]['additional_updates']:08d}"
        if not (checkpoint / 'COMPLETE').exists():
            self.extension_status(domain, state='training', stage='all_C_epoch4')
            args, _ = training_args(self.extension_config, domain)
            self.command(args, domain, 'c_extension_train_epoch4', gpu)
        validate_checkpoint(checkpoint, run, base.read(run / 'run_config.json'))
        for variant in ('C', 'A', 'B'):
            for split in ('validation', 'test'):
                self.extension_status(domain, state='evaluating', stage=f'epoch4_{variant}_{split}')
                args, directory = evaluation_args(self.extension_config, domain, variant, split, checkpoint)
                if not (directory / 'COMPLETE').exists():
                    self.command(args, domain, f'c_extension_ep4_{variant}_{split}', gpu)
                base.seals(directory)
                metric = directory / 'metrics'
                if not (metric / 'COMPLETE').exists():
                    args = [str(base.PYTHON), '-B', str(ROOT / 'scripts/evaluate_sidreasoner_tiger_prior_c_extension.py'),
                            'metrics', '--evaluation', str(directory), '--labels', str(base.labels(domain, split)),
                            '--out', str(metric), '--reference-evaluation',
                            str(self.out / 'eval' / domain / 'sft' / variant / 'epoch0' / split)]
                    self.command(args, domain, f'c_extension_metrics_ep4_{variant}_{split}')
                base.seals(metric)
        for kind in ('rating', 'usersim'):
            self.extension_status(domain, state='evaluating', stage='epoch4_ood_' + kind)
            directory = self.extension_out / 'ood' / domain / 'tiltsoft/epoch4' / kind
            if not (directory / 'COMPLETE').exists():
                args = [str(base.PYTHON), '-B', str(ROOT / 'scripts/evaluate_sidreasoner_tiger_prior_c_extension_ood.py'),
                        '--model', str(base.MODEL), '--model-lock', str(base.MODEL_LOCK),
                        '--adapter', str(checkpoint), '--out', str(directory), '--domain', domain,
                        '--arm', 'tiltsoft', '--epoch', '4', '--kind', kind]
                if (directory / 'run_config.json').exists():
                    args.append('--resume')
                self.command(args, domain, 'c_extension_ood_ep4_' + kind, gpu)
            base.seals(directory)
        evidence = {str((checkpoint / 'COMPLETE').relative_to(self.extension_out)): base.sha256_file(checkpoint / 'COMPLETE')}
        for path in (self.extension_out / 'eval' / domain).glob('*/*/epoch4/*/COMPLETE'):
            base.seals(path.parent)
            base.seals(path.parent / 'metrics')
            evidence[str(path.relative_to(self.extension_out))] = base.sha256_file(path)
            evidence[str((path.parent / 'metrics/COMPLETE').relative_to(self.extension_out))] = base.sha256_file(path.parent / 'metrics/COMPLETE')
        for kind in ('rating', 'usersim'):
            path = self.extension_out / 'ood' / domain / 'tiltsoft/epoch4' / kind / 'COMPLETE'
            evidence[str(path.relative_to(self.extension_out))] = base.sha256_file(path)
        base.require(len(evidence) == 15, 'Extension must contain one endpoint, six inferences, six metrics, two OOD leaves')
        base.atomic_json(self.extension_out / 'domains' / domain / 'COMPLETE',
                         {'status': 'PASS', 'time': base.now(), 'domain': domain,
                          'schema': 'sidreasoner_tiger_prior_c_extension_domain_complete_v1',
                          'config_sha256': base.sha256_file(self.extension_out / 'experiment_config.json'),
                          'evidence_files_sha256': evidence, 'evidence_root': str(self.extension_out)})
        audit_domain_completion(self.extension_config, domain)
        self.extension_status(domain, state='complete', stage='epoch4_all_C_and_all_evaluations_complete')
        self.extension_report()

    def extension_report(self):
        with _EXTENSION_REPORT_LOCK:
            entries, ood = [], []
            for p in sorted((self.extension_out / 'eval').glob('*/*/*/epoch4/*/metrics/COMPLETE')):
                base.seals(p.parent)
                entries.append({'path': str(p.parent), 'metrics': base.read(p.parent / 'metrics.json')})
            for p in sorted((self.extension_out / 'ood').glob('*/*/epoch4/*/COMPLETE')):
                base.seals(p.parent)
                ood.append({'path': str(p.parent), 'metrics': base.read(p.parent / 'metrics.json')})
            complete = all((self.extension_out / 'domains' / d / 'COMPLETE').exists() for d in base.DOMAINS)
            payload = {'status': 'complete' if complete else 'interim', 'in_domain': entries, 'ood': ood,
                       'training': self.extension_config['training'],
                       'parent_out': str(self.out), 'selection': 'fixed fourth epoch; historical OOD is not blind test'}
            base.atomic_json(self.extension_out / 'comparison.json', payload)
            lines = ['# 方案 B：第4轮全部使用无排名 C 数据', '',
                     '从各域原方案 B 第3轮继续一轮。保留 AdamW 状态与 RNG，重启 LR1e-6、warmup50、单轮 cosine。',
                     '冻结参考仍为 SFT4375；保持原 soft 目标、0.001 KL、natural1/injected0.1 权重。', '',
                     '| 域 | 模式 | split | N | R@5 | NDCG@5 | NDCG@10 |',
                     '|---|---|---|---:|---:|---:|---:|']
            for entry in entries:
                m = entry['metrics']; scores = m['overall']['models']['decider']
                variant = Path(entry['path']).parents[2].name
                lines.append(f"| {m['domain']} | {variant} | {m['split']} | {m['n_questions']} | {scores['recall_at_5']:.4%} | {scores['ndcg_at_5']:.6f} | {scores['ndcg_at_10']:.6f} |")
            lines += ['', '| 训练域 | 域外任务 | N | Acc | Macro-F1 | 期望 Pearson | 期望 Spearman |',
                      '|---|---|---:|---:|---:|---:|---:|']
            def fmt(v): return '—' if v is None else f'{v:.4f}'
            for entry in ood:
                result = entry['metrics']
                for task, m in result['tasks'].items():
                    lines.append(f"| {result['config']['domain_trained']} | {task} | {m['n_questions']} | {m['accuracy']:.2%} | {m['macro_f1']:.4f} | {fmt(m.get('expected_pearson'))} | {fmt(m.get('expected_spearman'))} |")
            lines += ['', '主结果为 C，无排名；A/B 为诊断。自然 Top10 评测不补 GT。',
                      '此为同一训练集上的额外一轮，不是新数据泛化实验；历史域外测试曾多次查看。', '']
            temporary = self.extension_out / 'report.md.tmp'
            temporary.write_text('\n'.join(lines)); temporary.replace(self.extension_out / 'report.md')
            if complete:
                base.require(len(entries) == 18 and len(ood) == 6, 'Extension final expected coverage differs')
                leaf_evidence = {}
                for domain in base.DOMAINS:
                    marker = audit_domain_completion(self.extension_config, domain)
                    leaf_evidence.update(marker['evidence_files_sha256'])
                    path = self.extension_out / 'domains' / domain / 'COMPLETE'
                    leaf_evidence[str(path.relative_to(self.extension_out))] = base.sha256_file(path)
                evidence = {str(self.extension_out / name): base.sha256_file(self.extension_out / name)
                            for name in ('experiment_config.json', 'comparison.json', 'report.md')}
                from append_mixed_experiment_report import append_immutable_report
                append_immutable_report(self.extension_out / 'report.md', self.extension_config['report_anchor'],
                                        '方案B新增第4轮：全量无排名C训练', evidence, self.extension_out / 'report_append')
                base.atomic_json(self.extension_out / 'COMPLETE', {'status': 'PASS', 'time': base.now(),
                                 'files_sha256': {**{Path(k).name: v for k, v in evidence.items()}, **leaf_evidence},
                                 'domains': {d: base.sha256_file(self.extension_out / 'domains' / d / 'COMPLETE') for d in base.DOMAINS}})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-out', default=str(base.DEFAULT_OUT))
    parser.add_argument('--out', default=str(DEFAULT_OUT))
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    parent, out = Path(args.parent_out).resolve(), Path(args.out).resolve()
    if args.prepare_only:
        prepare_extension(parent, out)
        return
    config = base.read(out / 'experiment_config.json')
    base.require(config['parent_out'] == str(parent) and config['out'] == str(out), 'Extension output identity differs')
    with (parent / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        controller = CExtensionController(parent, base.read(parent / 'experiment_config.json'), config)
        signal.signal(signal.SIGTERM, lambda *_: controller.stop.set())
        signal.signal(signal.SIGINT, lambda *_: controller.stop.set())
        controller.run()


if __name__ == '__main__':
    main()
