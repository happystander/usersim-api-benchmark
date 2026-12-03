#!/usr/bin/env python3
"""Validation-selected SASRec retrieval followed by frozen TIGER-RL reranking.

Each domain runs after its full all-C fourth-epoch evaluation, within the same
GPU reservation. The original experiment and all its remaining arms continue
after this independent transfer experiment. No Decider parameters are updated.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import signal
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('scripts', 'src', 'vendor/decider')]
import run_sidreasoner_tiger_prior_c_extension as extension

base = extension.base
DEFAULT_OUT = ROOT / 'runs/sidreasoner_sasrec_tiger_rl_transfer_20261020'
OFFICIAL = ROOT / 'data/processed/sidreasoner_tiger_20261015'
SCHEMA = 'sidreasoner_sasrec_tiger_rl_transfer_campaign_v1'
TRIALS = ('lr1e3', 'lr3e4')
VARIANTS = ('C', 'A')
SPLITS = ('validation', 'test')
OFFICIAL_MANIFESTS = {
    'amazon_industrial': 'aa08fa95ef718561f1385d1cd9c7385b6227517eca5f389fe0a4e4aadb1189b5',
    'amazon_games': 'c133c32ae3120286de5c2df8263cc3c628e393b239d2a532e93160f2850799b5',
    'amazon_office': 'bf15b50ba62cd928d716e0e9d5877bcca88fe0c212f80656d590635d2ece56cb',
}
PROTOCOL_AUDIT = ROOT / 'results/sidreasoner_sasrec_transfer_protocol_audit_20261020.json'
_REPORT_LOCK = threading.RLock()


def adapter_path(extension_out, domain):
    steps = extension.COUNTS[domain]
    steps = (steps + 47) // 48
    return Path(extension_out) / 'train' / domain / 'tiltsoft/checkpoints' / f'step_{steps:08d}'


def runtime_sources():
    from decider_usersim.sidreasoner_sasrec import source_identity
    import evaluate_sidreasoner_sasrec_transfer as evaluation
    return sorted(set((*extension.runtime_sources(), *source_identity(ROOT), *evaluation.SOURCES,
                       'scripts/run_sidreasoner_sasrec_tiger_rl_transfer.py',
                       'scripts/handoff_sidreasoner_sasrec_tiger_rl_transfer.py')))


def prepare(parent, extension_out, out):
    from train_sidreasoner_tiger_prior_c_extension import verify_extension_adapter
    parent, extension_out, out = map(lambda p: Path(p).resolve(), (parent, extension_out, out))
    original = base.read(parent / 'experiment_config.json')
    extension_config = base.read(extension_out / 'experiment_config.json')
    extension.verify_extension(extension_config)
    base.require(extension_config['parent_out'] == str(parent), 'Wrong parent extension experiment')
    base.require(out not in (parent, extension_out) and not out.is_relative_to(parent)
                 and not out.is_relative_to(extension_out), 'Transfer output must be independent')
    sources = {name: base.sha256_file(ROOT / name) for name in runtime_sources()}
    inputs, domains = {}, {}
    for domain in base.DOMAINS:
        data = OFFICIAL / domain
        base.seals(data)
        base.require(base.sha256_file(data / 'manifest.json') == OFFICIAL_MANIFESTS[domain],
                     'Author dataset changed: ' + domain)
        manifest = base.read(data / 'manifest.json')
        inputs[str(data)] = {name: base.sha256_file(data / name) for name in ('manifest.json', 'COMPLETE')}
        policy = adapter_path(extension_out, domain)
        verify_extension_adapter(policy, domain)
        inputs[str(policy)] = {name: base.sha256_file(policy / name)
                               for name in ('COMPLETE', 'run_config.json', 'progress.json')}
        domains[domain] = {'data': str(data), 'counts': manifest['counts'], 'n_catalog_items': manifest['n_items'],
                           'rl_adapter': str(policy), 'rl_adapter_sha256': base.sha256_file(policy / 'adapter_model.safetensors'),
                           'cumulative_rl_epoch': 4, 'physical_gpu': base.GPU_ASSIGNMENTS[domain][0],
                           'gpu_uuid': base.GPU_ASSIGNMENTS[domain][1]}
    inputs[str(PROTOCOL_AUDIT.parent)] = {PROTOCOL_AUDIT.name: base.sha256_file(PROTOCOL_AUDIT)}
    config = {'schema': SCHEMA, 'parent_out': str(parent), 'extension_out': str(extension_out), 'out': str(out),
              'parent_config_sha256': base.sha256_file(parent / 'experiment_config.json'),
              'extension_config_sha256': base.sha256_file(extension_out / 'experiment_config.json'),
              'source_sha256': sources, 'inputs': inputs, 'domains': domains,
              'sasrec': {'trials': {'lr1e3': .001, 'lr3e4': .0003}, 'hidden_dim': 128, 'layers': 2,
                         'heads': 2, 'dropout': .2, 'weight_decay': .01, 'batch_size': 256,
                         'max_epochs': 100, 'min_epochs': 20, 'patience': 15, 'seed': 20261020,
                         'objective': 'full-catalog CE at the explicit target of each official train query',
                         'history_window': 10, 'catalog': 'entire declared author item catalog, including cold items',
                         'seen_filter': False, 'selection': 'full validation exact-item NDCG@10; fixed trial-order ties'},
              'reranking': {'policy': 'corresponding domain TIGER-trained scheme-B all-C epoch4; frozen',
                            'candidate_k': 10, 'gt_injection': False, 'score': 'native joint T=1 option probability',
                            'score_fusion': False, 'ties': 'preserve original SASRec ranking',
                            'candidate_unit': 'actual catalog item; no SID alias credit',
                            'variants': list(VARIANTS), 'primary': 'C', 'rank_provider_for_A': 'SASRec'},
              'evaluation': {'splits': list(SPLITS), 'complete_author_rows': True,
                             'retains_gt_missing_from_candidates': True, 'no_test_feedback': True,
                             'bootstrap': 'paired user-cluster bootstrap, 2000 resamples, seed20261020'},
              'insertion': 'after same-domain complete all-C epoch4; before resuming original ablation arms',
              'report_anchor': 'sidreasoner-sasrec-tiger-rl-transfer-20261020'}
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = out / 'experiment_config.json'
        if path.exists():
            base.require(base.read(path) == config, 'Immutable transfer configuration differs')
        else:
            base.atomic_json(path, config)
            for name in sources:
                target = out / 'provenance' / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((ROOT / name).read_bytes())
        base.atomic_json(out / 'PREPARED.json', {'status': 'PASS', 'time': base.now(),
                         'config_sha256': base.sha256_file(path), 'cuda_loaded': False})
    return config


def verify_transfer(config):
    out, parent, extra = map(Path, (config['out'], config['parent_out'], config['extension_out']))
    base.require(config.get('schema') == SCHEMA and base.read(out / 'experiment_config.json') == config,
                 'Transfer configuration changed')
    base.require(base.sha256_file(parent / 'experiment_config.json') == config['parent_config_sha256']
                 and base.sha256_file(extra / 'experiment_config.json') == config['extension_config_sha256'],
                 'Parent experiment identity changed')
    base.verify_frozen(config)
    for name, expected in config['source_sha256'].items():
        base.require(base.sha256_file(out / 'provenance' / name) == expected, 'Transfer snapshot changed: ' + name)


def trial_args(config, domain, trial, *, prepare_only=False):
    out = Path(config['out']) / ('preflight' if prepare_only else 'sasrec') / domain
    if not prepare_only:
        out = out / 'trials'
    out = out / trial
    args = [str(base.PYTHON), '-B', str(ROOT / 'scripts/train_sidreasoner_sasrec_transfer.py'),
            '--mode', 'prepare' if prepare_only else 'train', '--data-dir', config['domains'][domain]['data'],
            '--out', str(out), '--trial', trial]
    return args, out


def export_args(config, domain):
    out = Path(config['out']) / 'retrieval' / domain
    trials = [trial_args(config, domain, trial)[1] for trial in TRIALS]
    return ([str(base.PYTHON), '-B', str(ROOT / 'scripts/train_sidreasoner_sasrec_transfer.py'),
             '--mode', 'select-export', '--data-dir', config['domains'][domain]['data'],
             '--out', str(out), '--trial-dirs', *map(str, trials)], out)


def paths(config, domain, variant, split):
    root = Path(config['out'])
    return {'native': root / 'native' / domain / variant / split,
            'labels': root / 'labels' / domain / variant / split,
            'eval': root / 'eval' / domain / variant / split}


def audit_export(directory):
    directory = Path(directory)
    marker = base.read(directory / 'COMPLETE')
    base.require(marker.get('schema') == 'sidreasoner_sasrec_transfer_v1_export'
                 and marker.get('status') == 'PASS'
                 and marker.get('selection_sha256') == base.sha256_file(directory / 'selection.json'),
                 'Unsealed SASRec model selection')
    for split in SPLITS:
        base.require(marker['split_complete_sha256'][split] == base.sha256_file(directory / split / 'COMPLETE'),
                     'SASRec split completion changed')
        base.seals(directory / split)
    return marker


def audit_native_labels(native, labeldir):
    from decider_usersim.sidreasoner_sasrec_transfer_rerank import TransferDataset
    data = TransferDataset(native)
    labeldir = Path(labeldir)
    marker, manifest = base.read(labeldir / 'COMPLETE'), base.read(labeldir / 'manifest.json')
    base.require(marker.get('status') == 'PASS'
                 and marker.get('manifest_sha256') == base.sha256_file(labeldir / 'manifest.json')
                 and manifest['native_manifest_sha256'] == base.sha256_file(Path(native) / 'manifest.json')
                 and manifest['labels_sha256'] == base.sha256_file(labeldir / manifest['labels_file'])
                 and manifest['n_questions'] == len(data), 'Native/label cache identity differs')
    return data


def quarantine_incomplete(directory, output_root):
    directory, output_root = Path(directory).resolve(), Path(output_root).resolve()
    base.require(directory != output_root and directory.is_relative_to(output_root),
                 'Partial-result recovery must remain inside this transfer run')
    if directory.exists() and not (directory / 'COMPLETE').exists():
        target = directory.with_name('.' + directory.name + '.interrupted.' + str(time.time_ns()))
        directory.rename(target)
        return target
    return None


class TransferController(extension.CExtensionController):
    def __init__(self, parent, original, extra_config, transfer_config):
        self.transfer_config = transfer_config
        verify_transfer(transfer_config)
        super().__init__(parent, original, extra_config)
        self.transfer_out = Path(transfer_config['out'])
        self.transfer_lock = threading.RLock()
        self.transfer_state = {'schema': SCHEMA + '_status', 'pid': os.getpid(), 'state': 'running',
                               'domains': {d: {'state': 'waiting_for_epoch4_evaluation'} for d in base.DOMAINS}}
        self.state['sasrec_transfer_out'] = str(self.transfer_out)
        self.transfer_status(base.DOMAINS[0], state='waiting_for_epoch4_evaluation')

    def verify_sources(self):
        super().verify_sources()
        verify_transfer(self.transfer_config)

    def transfer_status(self, domain, **fields):
        with self.transfer_lock:
            self.transfer_state['domains'][domain].update(fields)
            self.transfer_state['time'] = base.now()
            states = [v['state'] for v in self.transfer_state['domains'].values()]
            self.transfer_state['state'] = 'failed' if 'failed' in states else 'complete' if all(s == 'complete' for s in states) else 'running'
            base.atomic_json(self.transfer_out / 'status.json', self.transfer_state)

    def ood(self, domain, arm, epoch, adapter, gpu):
        # Keep errors in the new transfer stage separate from the already
        # completed all-C stage. Its parent's generic catch would otherwise
        # mislabel a SASRec failure as a failure of the old epoch-four result.
        extension.recovery.RecoveryController.ood(self, domain, arm, epoch, adapter, gpu)
        if arm == 'tiltsoft' and epoch == 3:
            self.extension(domain, adapter, gpu)

    def extension(self, domain, adapter, gpu):
        # An already sealed extension must not be rewritten on re-entry, even
        # if the parent controller has advanced into a subsequent loss arm.
        marker = self.extension_out / 'domains' / domain / 'COMPLETE'
        if marker.exists():
            extension.audit_domain_completion(self.extension_config, domain)
        else:
            try:
                super().extension(domain, adapter, gpu)
            except BaseException as error:
                self.extension_status(domain, state='failed', error=repr(error))
                raise
        try:
            self.transfer(domain, gpu)
        except BaseException as error:
            self.transfer_status(domain, state='failed', error=repr(error))
            raise

    def transfer(self, domain, gpu):
        import train_sidreasoner_sasrec_transfer as trainer
        from evaluate_sidreasoner_sasrec_transfer import audit_evaluation
        self.verify_sources()
        done = self.transfer_out / 'domains' / domain / 'COMPLETE'
        if done.exists():
            self.audit_domain(domain)
            self.transfer_status(domain, state='complete', stage='sasrec_training_and_transfer_evaluation_complete')
            return
        for trial in TRIALS:
            args, run = trial_args(self.transfer_config, domain, trial)
            self.transfer_status(domain, state='training_sasrec', stage=trial)
            if not (run / 'COMPLETE').exists():
                self.command(args, domain, 'sasrec_transfer_train_' + trial, gpu)
            trainer.verify_trial(run)
        args, retrieval = export_args(self.transfer_config, domain)
        self.transfer_status(domain, state='retrieving', stage='validation_selected_full_catalog_top10')
        if not (retrieval / 'COMPLETE').exists():
            self.command(args, domain, 'sasrec_transfer_select_export', gpu)
        audit_export(retrieval)
        for variant in VARIANTS:
            for split in SPLITS:
                location = paths(self.transfer_config, domain, variant, split)
                native, labels, evaluation = (location[k] for k in ('native', 'labels', 'eval'))
                self.transfer_status(domain, state='building_inputs', stage=f'{variant}_{split}')
                if not (native / 'COMPLETE').exists() or not (labels / 'COMPLETE').exists():
                    args = [str(base.PYTHON), '-B', str(ROOT / 'scripts/build_sidreasoner_sasrec_transfer_native.py'),
                            '--data', self.transfer_config['domains'][domain]['data'],
                            '--rankings', str(retrieval / split), '--split', split,
                            '--tokenizer', str(base.MODEL), '--variant', variant,
                            '--out', str(native), '--labels-out', str(labels)]
                    if native.exists() or labels.exists():
                        args.append('--resume')
                    self.command(args, domain, f'sasrec_transfer_build_{variant}_{split}')
                audit_native_labels(native, labels)
                self.transfer_status(domain, state='reranking', stage=f'{variant}_{split}')
                if not (evaluation / 'COMPLETE').exists():
                    args = [str(base.PYTHON), '-B', str(ROOT / 'scripts/evaluate_sidreasoner_sasrec_transfer.py'), 'infer',
                            '--data', str(native), '--adapter', self.transfer_config['domains'][domain]['rl_adapter'],
                            '--model', str(base.MODEL), '--model-lock', str(base.MODEL_LOCK),
                            '--domain', domain, '--variant', variant, '--device', str(base.GPU_ASSIGNMENTS[domain][0]),
                            '--out', str(evaluation), '--micro-max-rows', '12', '--micro-max-tokens', '32768']
                    if (evaluation / 'run_config.json').exists():
                        args.append('--resume')
                    self.command(args, domain, f'sasrec_transfer_infer_{variant}_{split}', gpu)
                audit_evaluation(evaluation)
                metric = evaluation / 'metrics'
                if not (metric / 'COMPLETE').exists():
                    quarantine_incomplete(metric, self.transfer_out)
                    args = [str(base.PYTHON), '-B', str(ROOT / 'scripts/evaluate_sidreasoner_sasrec_transfer.py'), 'metrics',
                            '--evaluation', str(evaluation), '--labels', str(labels), '--out', str(metric),
                            '--bootstrap-resamples', '2000', '--seed', '20261020']
                    self.command(args, domain, f'sasrec_transfer_metrics_{variant}_{split}')
                base.seals(metric)
                self.report_transfer()
        evidence = self.collect_domain(domain)
        base.atomic_json(done, {'schema': SCHEMA + '_domain', 'status': 'PASS', 'domain': domain,
                         'time': base.now(), 'config_sha256': base.sha256_file(self.transfer_out / 'experiment_config.json'),
                         'evidence_files_sha256': evidence})
        self.audit_domain(domain)
        self.transfer_status(domain, state='complete', stage='sasrec_training_and_transfer_evaluation_complete')
        self.report_transfer()

    def collect_domain(self, domain):
        import train_sidreasoner_sasrec_transfer as trainer
        from evaluate_sidreasoner_sasrec_transfer import audit_evaluation
        evidence = {}
        def pin(path): evidence[str(path.relative_to(self.transfer_out))] = base.sha256_file(path)
        for trial in TRIALS:
            run = trial_args(self.transfer_config, domain, trial)[1]
            trainer.verify_trial(run); pin(run / 'COMPLETE')
        retrieval = export_args(self.transfer_config, domain)[1]
        audit_export(retrieval); pin(retrieval / 'COMPLETE'); pin(retrieval / 'selection.json')
        for split in SPLITS:
            pin(retrieval / split / 'COMPLETE')
        for variant in VARIANTS:
            for split in SPLITS:
                location = paths(self.transfer_config, domain, variant, split)
                audit_native_labels(location['native'], location['labels'])
                audit_evaluation(location['eval']); base.seals(location['eval'] / 'metrics')
                for name in ('native', 'labels', 'eval'):
                    pin(location[name] / 'COMPLETE')
                pin(location['eval'] / 'metrics/COMPLETE')
        base.require(len(evidence) == 22, 'Transfer domain expected coverage differs')
        return evidence

    def audit_domain(self, domain):
        path = self.transfer_out / 'domains' / domain / 'COMPLETE'
        marker = base.read(path)
        base.require(marker.get('schema') == SCHEMA + '_domain' and marker.get('status') == 'PASS'
                     and marker.get('domain') == domain
                     and marker.get('config_sha256') == base.sha256_file(self.transfer_out / 'experiment_config.json')
                     and marker.get('evidence_files_sha256') == self.collect_domain(domain),
                     'Transfer completion identity or full payload differs')
        return marker

    def report_transfer(self):
        with _REPORT_LOCK:
            entries = []
            for p in sorted((self.transfer_out / 'eval').glob('*/*/*/metrics/COMPLETE')):
                base.seals(p.parent)
                entries.append({'path': str(p.parent), 'metrics': base.read(p.parent / 'metrics.json')})
            complete = all((self.transfer_out / 'domains' / d / 'COMPLETE').exists() for d in base.DOMAINS)
            payload = {'status': 'complete' if complete else 'interim', 'results': entries,
                       'metric_unit': 'exact author item ID; no SID group credit',
                       'policy': 'frozen corresponding TIGER-trained RL epoch4, no SASRec adaptation',
                       'selection': self.transfer_config['sasrec']['selection']}
            base.atomic_json(self.transfer_out / 'comparison.json', payload)
            lines = ['# SASRec → TIGER-RL 跨召回器重排', '',
                     '各域在作者训练划分独立训练 SASRec；两个固定学习率仅凭完整验证集 NDCG@10 选择。',
                     '使用各域 TIGER-RL 第4轮冻结权重，联合选项概率直接排序；C 无排名，A 提供 SASRec 排名。',
                     '全量自然 Top10，不补 GT、不屏蔽已看商品、不融合检索分数；精确商品 ID 命中，不给同 SID 别名计分。', '',
                     '| 域 | 模式 | split | N | R@1 原→重排 | R@5 原→重排 | R@10 | NDCG@5 原→重排 | NDCG@10 原→重排 |',
                     '|---|---|---|---:|---:|---:|---:|---:|---:|']
            for entry in entries:
                m = entry['metrics']; models = m['overall']['models']; a, b = models['sasrec'], models['decider']
                lines.append(f"| {m['domain']} | {m['variant']} | {m['split']} | {m['n_questions']} | "
                             f"{a['recall_at_1']:.4%}→{b['recall_at_1']:.4%} | {a['recall_at_5']:.4%}→{b['recall_at_5']:.4%} | "
                             f"{a['recall_at_10']:.4%} | {a['ndcg_at_5']:.6f}→{b['ndcg_at_5']:.6f} | {a['ndcg_at_10']:.6f}→{b['ndcg_at_10']:.6f} |")
            lines += ['', 'MRR@10、逐题结果、SID碰撞诊断与配对用户 bootstrap 区间见各 metrics.json。',
                      'R@10 在不改变候选集合的重排前后必须相同；GT 未召回的样本保留在分母。',
                      '本实验保留作者划分及其重叠窗口；缺少原始事件时间戳，无法独立验证严格时间切分或5-core。',
                      '精确商品指标与原 TIGER 的 SID 组指标不同，不能直接把两者数值当同口径相减。', '']
            temporary = self.transfer_out / 'report.md.tmp'
            temporary.write_text('\n'.join(lines)); temporary.replace(self.transfer_out / 'report.md')
            if complete:
                base.require(len(entries) == 12, 'Transfer final expected 3 domains × 2 variants × 2 splits')
                leaves = {}
                for domain in base.DOMAINS:
                    leaves.update(self.audit_domain(domain)['evidence_files_sha256'])
                    p = self.transfer_out / 'domains' / domain / 'COMPLETE'
                    leaves[str(p.relative_to(self.transfer_out))] = base.sha256_file(p)
                evidence = {str(self.transfer_out / name): base.sha256_file(self.transfer_out / name)
                            for name in ('experiment_config.json', 'comparison.json', 'report.md')}
                from append_mixed_experiment_report import append_immutable_report
                append_immutable_report(self.transfer_out / 'report.md', self.transfer_config['report_anchor'],
                                        'SASRec自然候选与TIGER-RL第4轮重排', evidence, self.transfer_out / 'report_append')
                base.atomic_json(self.transfer_out / 'COMPLETE', {'status': 'PASS', 'time': base.now(),
                                 'files_sha256': {**{Path(k).name: v for k, v in evidence.items()}, **leaves}})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent-out', default=str(base.DEFAULT_OUT))
    p.add_argument('--extension-out', default=str(extension.DEFAULT_OUT))
    p.add_argument('--out', default=str(DEFAULT_OUT))
    p.add_argument('--prepare-only', action='store_true')
    a = p.parse_args(argv)
    parent, extra, out = map(lambda x: Path(x).resolve(), (a.parent_out, a.extension_out, a.out))
    if a.prepare_only:
        prepare(parent, extra, out)
        return
    cfg = base.read(out / 'experiment_config.json')
    base.require((cfg['parent_out'], cfg['extension_out'], cfg['out']) == tuple(map(str, (parent, extra, out))),
                 'Transfer command paths changed')
    with (parent / 'controller.lock').open('a') as parent_lock, (out / 'controller.lock').open('a') as own_lock:
        fcntl.flock(parent_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(own_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        controller = TransferController(parent, base.read(parent / 'experiment_config.json'),
                                        base.read(extra / 'experiment_config.json'), cfg)
        signal.signal(signal.SIGTERM, lambda *_: controller.stop.set())
        signal.signal(signal.SIGINT, lambda *_: controller.stop.set())
        controller.run()


if __name__ == '__main__':
    main()
