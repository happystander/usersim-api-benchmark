#!/usr/bin/env python3
"""Replace only the invalid LETTER tokenizer choice in the four-retriever queue."""
from __future__ import annotations
import argparse
import fcntl
import os
from pathlib import Path
import signal
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('scripts', 'src', 'vendor/decider')]
import run_sidreasoner_multi_retriever_transfer as old

base = old.base
SCHEMA = 'sidreasoner_letter_collision_v2_campaign_v1'
DEFAULT_OUT = ROOT / 'runs/sidreasoner_letter_collision_v2_20261020'
TRIALS, VARIANTS, SPLITS = old.TRIALS, old.VARIANTS, old.SPLITS
REPORT_LOCK = threading.RLock()


def repair_driver():
    import train_sidreasoner_letter_collision_v2 as driver
    return driver


def runtime_sources():
    import evaluate_sidreasoner_letter_collision_v2 as evaluation
    return sorted(set(old.runtime_sources()) | set(repair_driver().source_identity(ROOT))
                  | set(evaluation.SOURCES) | {
                      'scripts/run_sidreasoner_letter_collision_v2_campaign.py',
                      'scripts/handoff_sidreasoner_letter_collision_v2.py'})


def prepare(parent_out, out):
    parent_out, out = map(lambda v: Path(v).resolve(), (parent_out, out))
    prior = base.read(parent_out / 'experiment_config.json'); old.verify_config(prior)
    base.require(out != parent_out and not out.is_relative_to(parent_out)
                 and not parent_out.is_relative_to(out), 'Repair outputs must be independent')
    sources = {name: base.sha256_file(ROOT / name) for name in runtime_sources()}
    cfg = {'schema': SCHEMA, 'out': str(out), 'previous_multi_out': str(parent_out),
           'previous_multi_config_sha256': base.sha256_file(parent_out / 'experiment_config.json'),
           'source_sha256': sources, 'inputs': prior['inputs'], 'domains': prior['domains'],
           'parent_out': prior['parent_out'], 'extension_out': prior['extension_out'],
           'sasrec_out': prior['sasrec_out'], 'implementation_revision': 'letter_collision_v2',
           'tokenizer': 'Choose minimum nearest-code collision among retained sealed source checkpoints, then official metadata-only last-level Sinkhorn repair, at most 20 iterations',
           'selection_scope': 'retained checkpoint candidates only; not all historical tokenizer epochs',
           'generator': 'two fresh T5 trials with original dimensions, temperature, seed, validation selection; never resume old-code generator',
           'unchanged': ['author data', 'Caser/GRU4Rec/HSTU and their completed outputs',
                         'frozen corresponding TIGER-RL epoch4 reranker', 'A/C natural Top10 full tests'],
           'legacy_letter_results': 'retained for diagnosis and excluded from corrected method comparison',
           'report_anchor': 'sidreasoner-multi-retriever-letter-collision-v2-20261020'}
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = out / 'experiment_config.json'
        if path.exists(): base.require(base.read(path) == cfg, 'Immutable repair configuration differs')
        else:
            base.atomic_json(path, cfg)
            for name in sources:
                target = out / 'provenance' / name
                target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes((ROOT / name).read_bytes())
        base.atomic_json(out / 'PREPARED.json', {'status': 'PASS', 'time': base.now(),
                         'config_sha256': base.sha256_file(path), 'gpu_started': False})
    return cfg


def verify_config(cfg):
    out, previous = Path(cfg['out']), Path(cfg['previous_multi_out'])
    base.require(cfg.get('schema') == SCHEMA and base.read(out / 'experiment_config.json') == cfg
                 and base.sha256_file(previous / 'experiment_config.json') == cfg['previous_multi_config_sha256'],
                 'Repair configuration or previous experiment identity changed')
    old.verify_config(base.read(previous / 'experiment_config.json')); base.verify_frozen(cfg)
    for name, expected in cfg['source_sha256'].items():
        base.require(base.sha256_file(out / 'provenance' / name) == expected, 'Repair source snapshot changed')


def trial_path(cfg, domain, trial):
    return Path(cfg['out']) / 'train/letter' / domain / 'trials' / trial


def paths(cfg, domain, variant, split):
    return {n: Path(cfg['out']) / n / 'letter' / domain / variant / split for n in ('native', 'labels', 'eval')}


def repair_command(cfg, domain, mode, out, *, trial=None):
    args = [str(base.PYTHON), '-B', str(ROOT / 'scripts/train_sidreasoner_letter_collision_v2.py'),
            '--mode', mode, '--data-dir', cfg['domains'][domain]['data'], '--out', str(out),
            '--seed', '20261020', '--source-tokenizer',
            str(Path(cfg['previous_multi_out']) / 'tokenizers' / domain),
            '--tokenizer-dir', str(Path(cfg['out']) / 'tokenizers' / domain)]
    if trial is not None: args += ['--trial', trial]
    return args


class RepairController(old.MultiRetrieverController):
    def __init__(self, cfg):
        self.repair_config = cfg; verify_config(cfg)
        self.repair_out = Path(cfg['out']); self.repair_lock = threading.RLock()
        super().__init__(base.read(Path(cfg['previous_multi_out']) / 'experiment_config.json'))
        self.repair_state = {'schema': SCHEMA + '_status', 'pid': os.getpid(), 'state': 'running',
                             'domains': {d: {'state': 'waiting_for_previous_work'} for d in base.DOMAINS}}
        self.state['letter_collision_v2_out'] = str(self.repair_out)
        self.repair_status(base.DOMAINS[0], state='waiting_for_previous_work')

    def verify_sources(self):
        super().verify_sources(); verify_config(self.repair_config)

    def repair_status(self, domain, *, model=None, **fields):
        with self.repair_lock:
            self.repair_state['domains'][domain].update(fields)
            self.repair_state['time'] = base.now()
            states = [d['state'] for d in self.repair_state['domains'].values()]
            self.repair_state['state'] = 'failed' if 'failed' in states else 'complete' if all(s == 'complete' for s in states) else 'running'
            base.atomic_json(self.repair_out / 'status.json', self.repair_state)

    def extension(self, domain, adapter, gpu):
        # Finish old C4 and SASRec, then preserve/finish the other three models.
        old.previous.TransferController.extension(self, domain, adapter, gpu)
        for model in ('caser', 'gru4rec', 'hstu'):
            self.repair_status(domain, state='waiting_for_other_retrievers', stage=model)
            try: old.MultiRetrieverController.run_model(self, domain, model, gpu)
            except BaseException as error:
                self.multi_status(domain, state='failed', error=repr(error)); raise
        try:
            self.run_repaired_letter(domain, 'letter', gpu)
            self.repair_status(domain, state='complete', stage='corrected_letter_and_reranking_complete')
            self.report_multi()
        except BaseException as error:
            # A new correction failure never relabels original completed results.
            self.repair_status(domain, state='failed', error=repr(error)); raise

    def ensure_legacy_tokenizer(self, domain, gpu):
        source = Path(self.repair_config['previous_multi_out']) / 'tokenizers' / domain
        if not (source / 'COMPLETE').exists():
            args = old.driver_command(self.multi_config, domain, 'letter', 'tokenize', source)
            self.command(args, domain, 'letter_collision_v2_source_tokenizer', gpu)
        from decider_usersim.sidreasoner_letter import verify_tokenizer
        verify_tokenizer(source)

    def run_repaired_letter(self, domain, model, gpu):
        from evaluate_sidreasoner_letter_collision_v2 import audit_evaluation
        cfg, out = self.repair_config, self.repair_out
        driver = repair_driver()
        marker = out / 'domains' / model / domain / 'COMPLETE'
        if marker.exists():
            self.audit_repair(domain, model)
            self.repair_status(domain, model=model, state='complete', stage='model_complete')
            return
        if model == 'letter':
            self.ensure_legacy_tokenizer(domain, gpu)
            tokenizer = out / 'tokenizers' / domain
            self.repair_status(domain, model=model, state='training', stage='tokenizer')
            if not (tokenizer / 'COMPLETE').exists():
                args = repair_command(cfg, domain, 'repair-tokenizer', tokenizer)
                self.command(args, domain, 'letter_collision_v2_repair_tokenizer', gpu)
        for trial in TRIALS:
            run = trial_path(cfg, domain, trial)
            self.repair_status(domain, model=model, state='training', stage=trial)
            if not (run / 'COMPLETE').exists():
                self.command(repair_command(cfg, domain, 'train', run, trial=trial),
                             domain, f'letter_collision_v2_{model}_train_{trial}', gpu)
            driver.verify_trial(run)
        retrieval = out / 'retrieval' / model / domain
        self.repair_status(domain, model=model, state='retrieving', stage='validation_selected_top10')
        if not (retrieval / 'COMPLETE').exists():
            args = repair_command(cfg, domain, 'select-export', retrieval)
            args += ['--trial-dirs', *[str(trial_path(cfg, domain, trial)) for trial in TRIALS]]
            self.command(args, domain, f'letter_collision_v2_{model}_export', gpu)
        driver.verify_export(retrieval)
        for variant in VARIANTS:
            for split in SPLITS:
                location = paths(cfg, domain, variant, split)
                native, labels, evaluation = (location[name] for name in ('native', 'labels', 'eval'))
                self.repair_status(domain, model=model, state='building_inputs', stage=f'{variant}_{split}')
                if not (native / 'COMPLETE').exists() or not (labels / 'COMPLETE').exists():
                    args = [str(base.PYTHON), '-B', str(ROOT / 'scripts/build_sidreasoner_letter_collision_v2_native.py'),
                            '--data', cfg['domains'][domain]['data'], '--retriever', model,
                            '--rankings', str(retrieval / split), '--split', split, '--tokenizer', str(base.MODEL),
                            '--variant', variant, '--out', str(native), '--labels-out', str(labels)]
                    if native.exists() or labels.exists():
                        args.append('--resume')
                    self.command(args, domain, f'letter_collision_v2_{model}_build_{variant}_{split}')
                old.audit_native_labels(native, labels)
                self.repair_status(domain, model=model, state='reranking', stage=f'{variant}_{split}')
                if not (evaluation / 'COMPLETE').exists():
                    args = [str(base.PYTHON), '-B', str(ROOT / 'scripts/evaluate_sidreasoner_letter_collision_v2.py'), 'infer',
                            '--data', str(native), '--adapter', cfg['domains'][domain]['rl_adapter'],
                            '--model', str(base.MODEL), '--model-lock', str(base.MODEL_LOCK),
                            '--domain', domain, '--variant', variant, '--device', str(base.GPU_ASSIGNMENTS[domain][0]),
                            '--out', str(evaluation), '--micro-max-rows', '12', '--micro-max-tokens', '32768']
                    if (evaluation / 'run_config.json').exists():
                        args.append('--resume')
                    self.command(args, domain, f'letter_collision_v2_{model}_infer_{variant}_{split}', gpu)
                audit_evaluation(evaluation)
                metrics = evaluation / 'metrics'
                if not (metrics / 'COMPLETE').exists():
                    old.previous.quarantine_incomplete(metrics, out)
                    args = [str(base.PYTHON), '-B', str(ROOT / 'scripts/evaluate_sidreasoner_letter_collision_v2.py'), 'metrics',
                            '--evaluation', str(evaluation), '--labels', str(labels), '--out', str(metrics),
                            '--bootstrap-resamples', '2000', '--seed', '20261020']
                    self.command(args, domain, f'letter_collision_v2_{model}_metrics_{variant}_{split}')
                base.seals(metrics)
                self.report_multi()
        evidence = self.collect_repair(domain, model)
        base.atomic_json(marker, {'schema': SCHEMA + '_model', 'status': 'PASS', 'time': base.now(),
                         'domain': domain, 'retriever_model': model,
                         'config_sha256': base.sha256_file(out / 'experiment_config.json'),
                         'evidence_files_sha256': evidence})
        self.audit_repair(domain, model)
        self.repair_status(domain, model=model, state='complete', stage='model_complete')
        self.report_multi()

    def collect_repair(self, domain, model):
        from evaluate_sidreasoner_letter_collision_v2 import audit_evaluation
        cfg, out, evidence = self.repair_config, self.repair_out, {}
        def pin(path):
            evidence[str(path.relative_to(out))] = base.sha256_file(path)
        for trial in TRIALS:
            run = trial_path(cfg, domain, trial)
            repair_driver().verify_trial(run)
            pin(run / 'COMPLETE')
        retrieval = out / 'retrieval' / model / domain
        repair_driver().verify_export(retrieval)
        pin(retrieval / 'COMPLETE'); pin(retrieval / 'selection.json')
        for split in SPLITS:
            pin(retrieval / split / 'COMPLETE')
        for variant in VARIANTS:
            for split in SPLITS:
                location = paths(cfg, domain, variant, split)
                old.audit_native_labels(location['native'], location['labels'])
                audit_evaluation(location['eval']); base.seals(location['eval'] / 'metrics')
                for name in ('native', 'labels', 'eval'):
                    pin(location[name] / 'COMPLETE')
                pin(location['eval'] / 'metrics/COMPLETE')
        if model == 'letter':
            pin(out / 'tokenizers' / domain / 'COMPLETE')
        base.require(len(evidence) == (23 if model == 'letter' else 22), 'Incomplete model evidence coverage')
        return evidence


    def audit_repair(self, domain, model='letter'):
        marker = base.read(self.repair_out / 'domains/letter' / domain / 'COMPLETE')
        base.require(marker.get('status') == 'PASS' and marker.get('schema') == SCHEMA + '_model'
                     and marker.get('domain') == domain and marker.get('retriever_model') == 'letter'
                     and marker.get('config_sha256') == base.sha256_file(self.repair_out / 'experiment_config.json')
                     and marker.get('evidence_files_sha256') == self.collect_repair(domain, 'letter'),
                     'Corrected LETTER completion or evidence changed')
        return marker

    def report_multi(self):
        with REPORT_LOCK:
            entries = []
            for root in (self.multi_out, self.repair_out):
                for marker in sorted((root / 'eval').glob('*/*/*/*/metrics/COMPLETE')):
                    model = marker.relative_to(root / 'eval').parts[0]
                    if (model == 'letter') != (root == self.repair_out): continue
                    base.seals(marker.parent)
                    entries.append({'path': str(marker.parent), 'metrics': base.read(marker.parent / 'metrics.json')})
            complete = all((self.multi_out / 'domains' / m / d / 'COMPLETE').exists()
                           for m in ('caser', 'gru4rec', 'hstu') for d in base.DOMAINS)
            complete = complete and all((self.repair_out / 'domains/letter' / d / 'COMPLETE').exists() for d in base.DOMAINS)
            payload = {'status': 'complete' if complete else 'interim', 'results': entries,
                       'letter_implementation_revision': 'letter_collision_v2',
                       'old_letter_excluded': True, 'metric_unit': 'exact catalog item ID'}
            base.atomic_json(self.repair_out / 'comparison.json', payload)
            lines = ['# 四种召回器重排：LETTER碰撞选模修正版', '',
                     'Caser/GRU4Rec/HSTU复用原封存结果；LETTER仅使用独立修正版，旧失效编码的结果不混入。',
                     'LETTER从仍保留的原tokenizer checkpoint按目录nearest碰撞率选取，再做官方末层metadata-only Sinkhorn修复。',
                     '仅对保留checkpoint择优，未声称是全部历史epoch的最佳；新编码后的T5从头训练，不续接旧generator。', '',
                     '| 模型 | 域 | 模式 | split | N | R@5 原→重排 | NDCG@5 原→重排 | NDCG@10 原→重排 |',
                     '|---|---|---|---|---:|---:|---:|---:|']
            for entry in entries:
                m = entry['metrics']; a, b = (m['overall']['models'][n] for n in ('retriever', 'decider'))
                lines.append(f"| {m['retriever_model']} | {m['domain']} | {m['variant']} | {m['split']} | {m['n_questions']} | "
                             f"{a['recall_at_5']:.4%}→{b['recall_at_5']:.4%} | {a['ndcg_at_5']:.6f}→{b['ndcg_at_5']:.6f} | "
                             f"{a['ndcg_at_10']:.6f}→{b['ndcg_at_10']:.6f} |")
            lines += ['', '完整作者划分，固定原域RL4权重，自然Top10不补GT；C无排名，A真实当前召回器排名。',
                      '以真实商品ID命中，不给SID别名信用；置信区间、MRR和碰撞诊断见各项metrics.json。', '']
            path = self.repair_out / 'report.md'; temp = path.with_suffix('.md.tmp')
            temp.write_text('\n'.join(lines)); temp.replace(path)
            if complete:
                base.require(len(entries) == 48, 'Corrected comparison needs all 48 model/domain/mode/split metrics')
                external, internal = {}, {}
                for domain in base.DOMAINS:
                    self.audit_repair(domain)
                    p = self.repair_out / 'domains/letter' / domain / 'COMPLETE'
                    internal[str(p.relative_to(self.repair_out))] = base.sha256_file(p)
                    for model in ('caser', 'gru4rec', 'hstu'):
                        self.audit_model(domain, model)
                        p = self.multi_out / 'domains' / model / domain / 'COMPLETE'
                        external[str(p)] = base.sha256_file(p)
                evidence = {str(self.repair_out / n): base.sha256_file(self.repair_out / n)
                            for n in ('experiment_config.json', 'comparison.json', 'report.md')}
                from append_mixed_experiment_report import append_immutable_report
                append_immutable_report(path, self.repair_config['report_anchor'], '四召回器重排与LETTER编码修复',
                                        evidence, self.repair_out / 'report_append')
                base.atomic_json(self.repair_out / 'COMPLETE', {'status': 'PASS', 'time': base.now(),
                                 'external_model_markers_sha256': external,
                                 'files_sha256': {**{Path(k).name: v for k, v in evidence.items()}, **internal}})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous-multi-out', default=str(old.DEFAULT_OUT))
    parser.add_argument('--out', default=str(DEFAULT_OUT)); parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv); out = Path(args.out).resolve()
    if args.prepare_only: prepare(args.previous_multi_out, out); return
    cfg = base.read(out / 'experiment_config.json')
    base.require(cfg['out'] == str(out) and cfg['previous_multi_out'] == str(Path(args.previous_multi_out).resolve()), 'Repair controller paths differ')
    with (Path(cfg['parent_out']) / 'controller.lock').open('a') as shared, (out / 'controller.lock').open('a') as lock:
        fcntl.flock(shared, fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        controller = RepairController(cfg)
        signal.signal(signal.SIGTERM, lambda *_: controller.stop.set())
        signal.signal(signal.SIGINT, lambda *_: controller.stop.set())
        controller.run()


if __name__ == '__main__': main()
