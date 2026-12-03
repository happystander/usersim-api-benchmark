"""Audit all real training datasets and the legacy reference without CUDA."""
from __future__ import annotations

import json
import os
import subprocess

import amazon_rerank_campaign_common as c
import run_amazon_sasrec_decider_rerank_v2 as campaign
import report_amazon_sasrec_decider_rerank_v2 as report


def main():
    c.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Real preflight must mask all CUDA devices')
    c.OUT.mkdir(parents=True, exist_ok=True)
    c.require(not (c.OUT / 'plan.json').exists(), 'Do not rewrite preflight of a frozen campaign')
    sources = {str(c.ROOT / name): c.digest(c.ROOT / name) for name in campaign.source_names()}
    collection, evidence = campaign.verify_dataset()
    domains = {}
    for domain in c.DOMAINS:
        command, _ = campaign.train_command(domain, campaign.TRIALS[0])
        script_index = command.index(str(c.ROOT / 'scripts/train_amazon_sasrec_v2.py'))
        command = [str(c.PYTHON), *command[script_index:]]
        target = c.OUT / 'preflight' / domain
        command[command.index('--out') + 1] = str(target)
        command += ['--prepare-only']
        env = c.environment(); env['CUDA_VISIBLE_DEVICES'] = ''
        with (c.OUT / ('preflight_' + domain + '.log')).open('a') as log:
            subprocess.run(command, cwd=c.ROOT, env=env, stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        proof, config = c.read(target / 'preflight.json'), c.read(target / 'run_config.json')
        c.require(proof['status'] == 'PASS' and proof['test_labels_loaded'] is False
                  and proof['domain'] == domain
                  and proof['validation_count'] == collection['domains'][domain]['counts']['validation'],
                  'Real full-domain train preflight differs from the protocol')
        c.require({str(c.ROOT / key): value for key, value in config['source_sha256'].items()}
                  == {str(c.ROOT / key): sources[str(c.ROOT / key)] for key in
                      ('scripts/train_amazon_sasrec_v2.py', 'src/decider_usersim/amazon_sasrec_v2.py')},
                  'Preflight used another training implementation')
        domains[domain] = proof
        for name in ('preflight.json', 'run_config.json'):
            evidence[str(target / name)] = c.digest(target / name)
    labels = [row for domain in c.DOMAINS for row in report.rows(c.DATA / domain / 'raw_test.jsonl')]
    c.require(len(labels) == 5000, 'Keep every original test query in reference audit')
    prepared = c.read(c.DATA / c.DOMAINS[0] / 'manifest.json')['original_target_identity']['prepared']
    legacy = report.legacy_rankings(c.PREVIOUS, prepared, labels, evidence)
    metrics = report.normalized_metrics(legacy, labels)
    metrics.pop('per_query')
    c.verify_files(sources); c.verify_files(evidence)
    receipt = {'status': 'PASS', 'time': c.now(), 'cuda_visible_devices': '',
               'test_used_for_selection': False, 'test_labels_loaded_by_trainer': False,
               'domains': domains, 'legacy_test_n': len(labels), 'legacy_reference_metrics': metrics,
               'source_sha256': sources, 'evidence_sha256': evidence}
    c.atomic_json(c.OUT / 'real_cpu_preflight.json', receipt)
    print(json.dumps({'status': 'PASS', 'domains': domains, 'legacy_test_n': len(labels)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
