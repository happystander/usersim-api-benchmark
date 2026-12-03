#!/usr/bin/env python3
"""Gate an inference campaign on a complete, GT-free compatibility smoke."""
import argparse
import hashlib
import json
from pathlib import Path

from metrics import atomic_json, require, validate_probability


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def validate(path):
    path = Path(path).resolve()
    proof = json.loads(path.read_text())
    require(proof.get('status') == 'PASS' and proof.get('n_failures') == 0
            and proof.get('n_rows') == 3, 'Compatibility smoke failed or is incomplete')
    require(path.name.endswith('.COMPLETE.json'), 'Unexpected smoke seal')
    prediction = path.with_name(path.name.removesuffix('.COMPLETE.json'))
    config = prediction.with_name(prediction.name + '.run_config.json')
    cfg = json.loads(config.read_text())
    require(sha(prediction) == proof['output_sha256'], 'Smoke predictions changed')
    # The producer binds configuration by canonical JSON hash, not pretty-print bytes.
    config_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=False,
                                         separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    require(config_sha == proof['config_sha256'], 'Smoke configuration changed')
    inputs = proof['input_identity']
    require(inputs['total_rows'] == inputs['assigned_rows'] == 3
            and inputs['num_shards'] == 1, 'Smoke row coverage changed')
    records = [json.loads(line) for line in prediction.read_text().splitlines()]
    require(len(records) == 3 and len({r['row_uid'] for r in records}) == 3,
            'Smoke prediction coverage changed')
    for row in records:
        require(row.get('config_sha256') == config_sha, 'Smoke record/config mismatch')
        validate_probability(row, len(row['probabilities']))
    return {'schema': 'baseline_compatibility_gate_v1', 'status': 'PASS',
            'purpose': 'Technical compatibility only; no GT read and no test-score selection',
            'smoke_seal_sha256': sha(path), 'config_sha256': config_sha,
            'model': cfg['model'], 'model_identity_sha256': cfg['model_identity_sha256'],
            'backend': cfg['backend'], 'dtype': cfg['dtype'], 'n_rows': 3,
            'production_inference_source_sha256': cfg['source_sha256'],
            'source_sha256': sha(__file__)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--proof', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    require(not args.output.exists(), 'Refusing to overwrite compatibility gate')
    atomic_json(args.output, validate(args.proof))


if __name__ == '__main__':
    main()
