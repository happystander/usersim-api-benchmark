#!/usr/bin/env python3
"""Train four additional retrievers and test frozen TIGER-RL transfer.

This separate controller extends the sealed SASRec queue without modifying any
of its runtime files. Each domain finishes prior promised work, inserts the
four-model comparison, then resumes the original loss-ablation queue.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import signal
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ('scripts', 'src', 'vendor/decider')]
import run_sidreasoner_sasrec_tiger_rl_transfer as previous
from build_sidreasoner_multi_retriever_native import driver_for, training_sources

base = previous.base
DEFAULT_OUT = ROOT / 'runs/sidreasoner_multi_retriever_transfer_20261020'
SCHEMA = 'sidreasoner_multi_retriever_transfer_campaign_v1'
MODELS = ('caser', 'gru4rec', 'hstu', 'letter')
TRIALS = ('lr1e3', 'lr3e4')
VARIANTS = ('C', 'A')
SPLITS = ('validation', 'test')
REPORT_LOCK = threading.RLock()


def runtime_sources():
    import evaluate_sidreasoner_multi_retriever as evaluation
    names = set(previous.runtime_sources()) | set(evaluation.SOURCES)
    for model in MODELS:
        names.update(training_sources(model))
    names.update(('scripts/run_sidreasoner_multi_retriever_transfer.py',
                  'scripts/handoff_sidreasoner_multi_retriever_transfer.py'))
    return sorted(names)


def prepare(sasrec_out, out):
    sasrec_out, out = map(lambda value: Path(value).resolve(), (sasrec_out, out))
    old = base.read(sasrec_out / 'experiment_config.json')
    previous.verify_transfer(old)
    protected = tuple(map(Path, (str(sasrec_out), old['parent_out'], old['extension_out'])))
    base.require(all(out != p and not out.is_relative_to(p) and not p.is_relative_to(out)
                     for p in protected), 'New outputs must be disjoint from previous experiments')
    sources = {name: base.sha256_file(ROOT / name) for name in runtime_sources()}
    from decider_usersim.sidreasoner_letter import semantic_identity
    semantic = semantic_identity()
    inputs = {name: dict(pins) for name, pins in old['inputs'].items()}
    inputs[semantic['path']] = dict(semantic['files_sha256'])
    cfg = {'schema': SCHEMA, 'out': str(out), 'sasrec_out': str(sasrec_out),
           'sasrec_config_sha256': base.sha256_file(sasrec_out / 'experiment_config.json'),
           'parent_out': old['parent_out'], 'extension_out': old['extension_out'],
           'domains': old['domains'], 'inputs': inputs, 'source_sha256': sources,
           'letter_semantic_model': semantic,
           'models': list(MODELS), 'trials': {'lr1e3': .001, 'lr3e4': .0003},
           'training': {'counts': {d: old['domains'][d]['counts'] for d in base.DOMAINS},
                        'split': 'unchanged author queries; one explicit train target per row',
                        'history': 'unchanged maximum ten-item author window; no overlapping-window merge',
                        'catalog': 'complete static author catalog, including cold items',
                        'selection': 'complete validation exact-item NDCG@10 only; test opened after selection seal',
                        'max_epochs': 100, 'min_epochs': 20, 'patience': 15,
                        'batch_size_classic_hstu': 256, 'batch_size_letter': 128, 'hidden_dim_classic': 128,
                        'seed': 20261020, 'checkpoint_retention': 'best and latest; full optimizer/RNG resume',
                        'objective_classic_hstu': 'full-catalog final-target cross entropy',
                        'letter': 'separate semantic/collaborative/diversity tokenizer then temperature-CE generator',
                        'letter_cf_source': 'same-domain validation-selected train-fit SASRec item embeddings',
                        'reproduction_scope': 'method structures adapted to one controlled author-query protocol; not paper benchmark replication'},
           'reranking': {'adapter_epoch': 4, 'frozen': True, 'new_decider_training': False,
                         'candidate_k': 10, 'gt_injection': False, 'seen_filter': False,
                         'variants': list(VARIANTS), 'primary': 'C', 'temperature': 1.,
                         'score_fusion': False, 'score': 'joint native option probability',
                         'rank_hint_provider': 'actual corresponding retriever',
                         'metric_unit': 'exact catalog item ID; no SID alias credit'},
           'evaluation': {'splits': list(SPLITS), 'full_author_rows': True,
                          'missing_gt_retained': True, 'paired_user_bootstrap_resamples': 2000},
           'insertion': 'after same-domain old epoch4 and SASRec transfer; before remaining ablation arms',
           'report_anchor': 'sidreasoner-multi-retriever-transfer-20261020'}
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = out / 'experiment_config.json'
        if path.exists():
            base.require(base.read(path) == cfg, 'Immutable multi-retriever configuration differs')
        else:
            base.atomic_json(path, cfg)
            for name in sources:
                target = out / 'provenance' / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((ROOT / name).read_bytes())
        base.atomic_json(out / 'PREPARED.json', {'status': 'PASS', 'time': base.now(),
                         'config_sha256': base.sha256_file(path), 'gpu_started': False})
    return cfg


def verify_config(cfg):
    out, old = Path(cfg['out']), Path(cfg['sasrec_out'])
    base.require(cfg.get('schema') == SCHEMA and base.read(out / 'experiment_config.json') == cfg,
                 'Multi-retriever configuration changed')
    base.require(base.sha256_file(old / 'experiment_config.json') == cfg['sasrec_config_sha256'],
                 'Previous SASRec configuration changed')
    previous.verify_transfer(base.read(old / 'experiment_config.json'))
    base.verify_frozen(cfg)
    for name, expected in cfg['source_sha256'].items():
        base.require(base.sha256_file(out / 'provenance' / name) == expected,
                     'Multi-retriever source snapshot changed: ' + name)


def driver_command(cfg, domain, model, mode, out, *, trial=None):
    script = 'train_sidreasoner_letter_transfer.py' if model == 'letter' else 'train_sidreasoner_multi_retriever.py'
    args = [str(base.PYTHON), '-B', str(ROOT / 'scripts' / script), '--mode', mode,
            '--data-dir', cfg['domains'][domain]['data'], '--out', str(out), '--seed', '20261020']
    if model == 'letter':
        args += ['--tokenizer-dir', str(Path(cfg['out']) / 'tokenizers' / domain),
                 '--cf-selection', str(Path(cfg['sasrec_out']) / 'retrieval' / domain / 'selection.json')]
    else:
        args += ['--model', model]
    if trial is not None:
        args += ['--trial', trial]
    return args


def trial_path(cfg, domain, model, trial, *, prepare_only=False):
    return Path(cfg['out']) / ('preflight' if prepare_only else 'train') / model / domain / 'trials' / trial


def paths(cfg, domain, model, variant, split):
    out = Path(cfg['out'])
    return {name: out / name / model / domain / variant / split for name in ('native', 'labels', 'eval')}


def audit_native_labels(native, labels):
    from decider_usersim.sidreasoner_multi_retriever_rerank import TransferDataset
    data = TransferDataset(native)
    labels = Path(labels)
    seal, manifest = base.read(labels / 'COMPLETE'), base.read(labels / 'manifest.json')
    base.require(seal.get('status') == 'PASS' and seal.get('manifest_sha256') == base.sha256_file(labels / 'manifest.json')
                 and manifest.get('native_manifest_sha256') == base.sha256_file(Path(native) / 'manifest.json')
                 and manifest.get('n_questions') == len(data)
                 and manifest.get('labels_sha256') == base.sha256_file(labels / manifest['labels_file']),
                 'Independent supervision binds another native cache')
    return data


class MultiRetrieverController(previous.TransferController):
    def __init__(self, cfg):
        self.multi_config = cfg
        verify_config(cfg)
        self.multi_out = Path(cfg['out'])
        self.multi_lock = threading.RLock()
        old = base.read(Path(cfg['sasrec_out']) / 'experiment_config.json')
        super().__init__(Path(cfg['parent_out']), base.read(Path(cfg['parent_out']) / 'experiment_config.json'),
                         base.read(Path(cfg['extension_out']) / 'experiment_config.json'), old)
        self.multi_state = {'schema': SCHEMA + '_status', 'pid': os.getpid(), 'state': 'running',
                            'domains': {d: {'state': 'waiting_for_previous_work',
                                'models': {m: {'state': 'pending'} for m in MODELS}} for d in base.DOMAINS}}
        self.state['multi_retriever_out'] = str(self.multi_out)
        self.multi_status(base.DOMAINS[0], state='waiting_for_previous_work')

    def verify_sources(self):
        super().verify_sources()
        verify_config(self.multi_config)

    def multi_status(self, domain, *, model=None, **fields):
        with self.multi_lock:
            record = self.multi_state['domains'][domain]
            record.update(fields)
            if model:
                record['current_model'] = model
                record['models'][model].update(fields)
                if fields.get('state') == 'complete' and not all(
                        v['state'] == 'complete' for v in record['models'].values()):
                    record['state'] = 'running'
            self.multi_state['time'] = base.now()
            states = [d['state'] for d in self.multi_state['domains'].values()]
            self.multi_state['state'] = 'failed' if 'failed' in states else 'complete' if all(s == 'complete' for s in states) else 'running'
            base.atomic_json(self.multi_out / 'status.json', self.multi_state)

    def extension(self, domain, adapter, gpu):
        # Prior C4 and SASRec errors retain their original statuses. New-stage
        # exceptions must never relabel an already completed older experiment.
        previous.TransferController.extension(self, domain, adapter, gpu)
        try:
            for model in MODELS:
                self.run_model(domain, model, gpu)
            self.multi_status(domain, state='complete', stage='all_four_retrievers_and_reranking_complete')
            self.report_multi()
        except BaseException as error:
            self.multi_status(domain, state='failed', error=repr(error))
            raise

    def run_model(self, domain, model, gpu):
        from evaluate_sidreasoner_multi_retriever import audit_evaluation
        cfg, out = self.multi_config, self.multi_out
        driver = driver_for(model)
        marker = out / 'domains' / model / domain / 'COMPLETE'
        if marker.exists():
            self.audit_model(domain, model)
            self.multi_status(domain, model=model, state='complete', stage='model_complete')
            return
        if model == 'letter':
            tokenizer = out / 'tokenizers' / domain
            self.multi_status(domain, model=model, state='training', stage='tokenizer')
            if not (tokenizer / 'COMPLETE').exists():
                args = driver_command(cfg, domain, model, 'tokenize', tokenizer)
                self.command(args, domain, 'multi_letter_tokenizer', gpu)
        for trial in TRIALS:
            run = trial_path(cfg, domain, model, trial)
            self.multi_status(domain, model=model, state='training', stage=trial)
            if not (run / 'COMPLETE').exists():
                self.command(driver_command(cfg, domain, model, 'train', run, trial=trial),
                             domain, f'multi_{model}_train_{trial}', gpu)
            driver.verify_trial(run)
        retrieval = out / 'retrieval' / model / domain
        self.multi_status(domain, model=model, state='retrieving', stage='validation_selected_top10')
        if not (retrieval / 'COMPLETE').exists():
            args = driver_command(cfg, domain, model, 'select-export', retrieval)
            args += ['--trial-dirs', *[str(trial_path(cfg, domain, model, trial)) for trial in TRIALS]]
            self.command(args, domain, f'multi_{model}_export', gpu)
        driver.verify_export(retrieval)
        for variant in VARIANTS:
            for split in SPLITS:
                location = paths(cfg, domain, model, variant, split)
                native, labels, evaluation = (location[name] for name in ('native', 'labels', 'eval'))
                self.multi_status(domain, model=model, state='building_inputs', stage=f'{variant}_{split}')
                if not (native / 'COMPLETE').exists() or not (labels / 'COMPLETE').exists():
                    args = [str(base.PYTHON), '-B', str(ROOT / 'scripts/build_sidreasoner_multi_retriever_native.py'),
                            '--data', cfg['domains'][domain]['data'], '--retriever', model,
                            '--rankings', str(retrieval / split), '--split', split, '--tokenizer', str(base.MODEL),
                            '--variant', variant, '--out', str(native), '--labels-out', str(labels)]
                    if native.exists() or labels.exists():
                        args.append('--resume')
                    self.command(args, domain, f'multi_{model}_build_{variant}_{split}')
                audit_native_labels(native, labels)
                self.multi_status(domain, model=model, state='reranking', stage=f'{variant}_{split}')
                if not (evaluation / 'COMPLETE').exists():
                    args = [str(base.PYTHON), '-B', str(ROOT / 'scripts/evaluate_sidreasoner_multi_retriever.py'), 'infer',
                            '--data', str(native), '--adapter', cfg['domains'][domain]['rl_adapter'],
                            '--model', str(base.MODEL), '--model-lock', str(base.MODEL_LOCK),
                            '--domain', domain, '--variant', variant, '--device', str(base.GPU_ASSIGNMENTS[domain][0]),
                            '--out', str(evaluation), '--micro-max-rows', '12', '--micro-max-tokens', '32768']
                    if (evaluation / 'run_config.json').exists():
                        args.append('--resume')
                    self.command(args, domain, f'multi_{model}_infer_{variant}_{split}', gpu)
                audit_evaluation(evaluation)
                metrics = evaluation / 'metrics'
                if not (metrics / 'COMPLETE').exists():
                    previous.quarantine_incomplete(metrics, out)
                    args = [str(base.PYTHON), '-B', str(ROOT / 'scripts/evaluate_sidreasoner_multi_retriever.py'), 'metrics',
                            '--evaluation', str(evaluation), '--labels', str(labels), '--out', str(metrics),
                            '--bootstrap-resamples', '2000', '--seed', '20261020']
                    self.command(args, domain, f'multi_{model}_metrics_{variant}_{split}')
                base.seals(metrics)
                self.report_multi()
        evidence = self.collect_model(domain, model)
        base.atomic_json(marker, {'schema': SCHEMA + '_model', 'status': 'PASS', 'time': base.now(),
                         'domain': domain, 'retriever_model': model,
                         'config_sha256': base.sha256_file(out / 'experiment_config.json'),
                         'evidence_files_sha256': evidence})
        self.audit_model(domain, model)
        self.multi_status(domain, model=model, state='complete', stage='model_complete')
        self.report_multi()

    def collect_model(self, domain, model):
        from evaluate_sidreasoner_multi_retriever import audit_evaluation
        cfg, out, evidence = self.multi_config, self.multi_out, {}
        def pin(path):
            evidence[str(path.relative_to(out))] = base.sha256_file(path)
        for trial in TRIALS:
            run = trial_path(cfg, domain, model, trial)
            driver_for(model).verify_trial(run)
            pin(run / 'COMPLETE')
        retrieval = out / 'retrieval' / model / domain
        driver_for(model).verify_export(retrieval)
        pin(retrieval / 'COMPLETE'); pin(retrieval / 'selection.json')
        for split in SPLITS:
            pin(retrieval / split / 'COMPLETE')
        for variant in VARIANTS:
            for split in SPLITS:
                location = paths(cfg, domain, model, variant, split)
                audit_native_labels(location['native'], location['labels'])
                audit_evaluation(location['eval']); base.seals(location['eval'] / 'metrics')
                for name in ('native', 'labels', 'eval'):
                    pin(location[name] / 'COMPLETE')
                pin(location['eval'] / 'metrics/COMPLETE')
        if model == 'letter':
            pin(out / 'tokenizers' / domain / 'COMPLETE')
        base.require(len(evidence) == (23 if model == 'letter' else 22), 'Incomplete model evidence coverage')
        return evidence

    def audit_model(self, domain, model):
        marker = base.read(self.multi_out / 'domains' / model / domain / 'COMPLETE')
        base.require(marker.get('schema') == SCHEMA + '_model' and marker.get('status') == 'PASS'
                     and marker.get('domain') == domain and marker.get('retriever_model') == model
                     and marker.get('config_sha256') == base.sha256_file(self.multi_out / 'experiment_config.json')
                     and marker.get('evidence_files_sha256') == self.collect_model(domain, model),
                     'Model completion identity or full payload changed')
        return marker

    def report_multi(self):
        with REPORT_LOCK:
            entries = []
            for path in sorted((self.multi_out / 'eval').glob('*/*/*/*/metrics/COMPLETE')):
                base.seals(path.parent)
                entries.append({'path': str(path.parent), 'metrics': base.read(path.parent / 'metrics.json')})
            complete = all((self.multi_out / 'domains' / m / d / 'COMPLETE').exists()
                           for m in MODELS for d in base.DOMAINS)
            base.atomic_json(self.multi_out / 'comparison.json', {
                'status': 'complete' if complete else 'interim', 'results': entries,
                'metric_unit': 'exact catalog item ID; no SID alias credit',
                'reranker': 'frozen corresponding-domain TIGER-RL cumulative epoch4'})
            lines = ['# Caser / GRU4Rec / HSTU / LETTER → TIGER-RL 重排', '',
                     '作者训练划分内独立训练召回器，只用完整验证集NDCG@10选模；测试自然Top10不补GT，不屏蔽历史商品。',
                     '原有TIGER-RL第4轮参数冻结，原生联合概率重排；C无排名提示，A给相应召回器真实排名。',
                     '所有测试样本保留，真实商品ID计分，同SID别名不命中；R@10应保持不变。', '',
                     '| 召回器 | 域 | 模式 | split | N | R@5 原→重排 | NDCG@5 原→重排 | NDCG@10 原→重排 |',
                     '|---|---|---|---|---:|---:|---:|---:|']
            for entry in entries:
                m = entry['metrics']; models = m['overall']['models']
                a, b = models['retriever'], models['decider']
                lines.append(f"| {m['retriever_model']} | {m['domain']} | {m['variant']} | {m['split']} | {m['n_questions']} | "
                             f"{a['recall_at_5']:.4%}→{b['recall_at_5']:.4%} | {a['ndcg_at_5']:.6f}→{b['ndcg_at_5']:.6f} | "
                             f"{a['ndcg_at_10']:.6f}→{b['ndcg_at_10']:.6f} |")
            lines += ['', 'R@1/10、MRR@10、用户聚类配对bootstrap区间及碰撞诊断见逐项metrics.json。',
                      '这是在共同数据协议下的结构适配实验，不等同于复现各原论文的数据集、损失和训练设置。',
                      '缺少作者原始事件时间戳，保留既有划分，不能额外证明严格时序或5-core。',
                      'LETTER先训练含语义重构、训练期协同与code多样性项的tokenizer，再做temperature CE生成器训练。', '']
            path = self.multi_out / 'report.md'; temp = path.with_suffix('.md.tmp')
            temp.write_text('\n'.join(lines)); temp.replace(path)
            if complete:
                base.require(len(entries) == 48, 'Expected 4 models × 3 domains × 2 variants × 2 splits')
                leaves = {}
                for model in MODELS:
                    for domain in base.DOMAINS:
                        leaves.update(self.audit_model(domain, model)['evidence_files_sha256'])
                        marker = self.multi_out / 'domains' / model / domain / 'COMPLETE'
                        leaves[str(marker.relative_to(self.multi_out))] = base.sha256_file(marker)
                evidence = {str(self.multi_out / n): base.sha256_file(self.multi_out / n)
                            for n in ('experiment_config.json', 'comparison.json', 'report.md')}
                from append_mixed_experiment_report import append_immutable_report
                append_immutable_report(path, self.multi_config['report_anchor'],
                                        '四种召回器与TIGER-RL冻结权重重排', evidence, self.multi_out / 'report_append')
                base.atomic_json(self.multi_out / 'COMPLETE', {'status': 'PASS', 'time': base.now(),
                                 'files_sha256': {**{Path(k).name: v for k, v in evidence.items()}, **leaves}})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sasrec-out', default=str(previous.DEFAULT_OUT))
    parser.add_argument('--out', default=str(DEFAULT_OUT))
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    out, old = Path(args.out).resolve(), Path(args.sasrec_out).resolve()
    if args.prepare_only:
        prepare(old, out)
        return
    cfg = base.read(out / 'experiment_config.json')
    base.require(cfg['out'] == str(out) and cfg['sasrec_out'] == str(old), 'Controller paths changed')
    parent = Path(cfg['parent_out'])
    with (parent / 'controller.lock').open('a') as shared_lock, (out / 'controller.lock').open('a') as lock:
        fcntl.flock(shared_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        controller = MultiRetrieverController(cfg)
        signal.signal(signal.SIGTERM, lambda *_: controller.stop.set())
        signal.signal(signal.SIGINT, lambda *_: controller.stop.set())
        controller.run()


if __name__ == '__main__':
    main()
