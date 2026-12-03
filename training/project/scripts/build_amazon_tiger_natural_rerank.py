#!/usr/bin/env python3
"""Build GT-free Decider inputs from independently sealed TIGER natural Top-10.

The SASRec native packing implementation is reused unchanged. Only the retrieval
provenance label differs; GT remains in a physically separate metric directory.
"""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
import build_decider_amazon_natural_rerank as native
from decider_usersim.amazon_natural_rerank import NaturalRerankDataset, digest, require

SOURCES = ('scripts/build_amazon_tiger_natural_rerank.py', *native.SOURCES)
RANK_SCHEMA = 'amazon_tiger_rank_v1'


def verify_rankings(paths, *, k=10, split='test'):
    """Bind actual model/query/source seals before any native cache is created."""
    require(k == 10, 'Primary TIGER reranking uses the complete natural Top-10')
    evidence = {}
    for name in paths:
        path = Path(name).resolve(); directory = path.parent
        manifest_path, marker_path = directory / 'ranking_manifest.json', directory / 'COMPLETE'
        marker = json.loads(marker_path.read_text()); manifest = json.loads(manifest_path.read_text())
        require(marker.get('status') == manifest.get('status') == 'PASS'
                and manifest.get('schema') == RANK_SCHEMA and manifest.get('k') == k
                and manifest.get('split', split) == split and manifest.get('masked_seen') is True
                and marker.get('ranking_manifest_sha256') == digest(manifest_path)
                and marker.get('files_sha256') == {'ranking_manifest.json': digest(manifest_path),
                                                  'predictions.jsonl': digest(path)}
                and path.name == 'predictions.jsonl' and manifest.get('predictions_sha256') == digest(path),
                'TIGER predictions are not a sealed, seen-masked natural Top-10')
        for source, expected in manifest.get('source_sha256', {}).items():
            source_path = Path(source) if Path(source).is_absolute() else ROOT / source
            require(digest(source_path) == expected, 'Frozen TIGER ranking source changed')
            evidence[str(source_path.resolve())] = expected
        require(bool(manifest.get('source_sha256')) and bool(manifest.get('checkpoint')),
                'TIGER ranking requires actual source and checkpoint identities')
        for member in (path, manifest_path, marker_path): evidence[str(member)] = digest(member)
    return evidence


def write_tiger_cache(*args, **kwargs):
    """New owned outputs only; reseal accurate retrieval provenance before return."""
    result, labels = native.write_cache(*args, **kwargs)
    out = Path(args[4] if len(args) > 4 else kwargs['out']).resolve()
    labels_out = Path(args[5] if len(args) > 5 else kwargs['labels_out']).resolve()
    result['candidate_policy'] = ('unchanged complete natural TIGER constrained-beam pool; '
                                  'no target injection; original rank/score never rendered')
    result['retriever'] = 'tiger'
    native.atomic(out / 'manifest.json', result)
    labels['native_manifest_sha256'] = digest(out / 'manifest.json')
    native.atomic(labels_out / 'manifest.json', labels)
    native.atomic(out / 'COMPLETE', {'status': 'PASS', 'manifest_sha256': digest(out / 'manifest.json')})
    native.atomic(labels_out / 'COMPLETE', {'status': 'PASS', 'manifest_sha256': digest(labels_out / 'manifest.json')})
    NaturalRerankDataset(out)
    return result, labels


def main(argv=None):
    from transformers import AutoTokenizer
    args = native.parse_args(argv)
    evidence = verify_rankings(args.rankings, k=args.k, split=args.split)
    for path in (*args.raw_history, args.metadata_db): evidence[str(Path(path).resolve())] = digest(path)
    for source in SOURCES: evidence[str(ROOT / source)] = digest(ROOT / source)
    database = sqlite3.connect('file:' + str(Path(args.metadata_db).resolve()) + '?mode=ro', uri=True)
    metadata_cache = {}
    def lookup(domain, items):
        for item in items:
            if (domain, item) not in metadata_cache:
                row = database.execute('SELECT payload FROM metadata WHERE domain=? AND item_id=?', (domain, item)).fetchone()
                metadata_cache[(domain, item)] = json.loads(row[0]) if row else {}
        return {item: metadata_cache[(domain, item)] for item in items}
    model = Path(args.model).resolve()
    pins = {name: digest(model / name) for name in ('tokenizer.json', 'tokenizer_config.json')}
    raw = (row for path in args.raw_history for row in native.read_rows(path))
    ranks = (row for path in args.rankings for row in native.read_rows(path))
    result, _ = write_tiger_cache(raw, ranks, lookup, AutoTokenizer.from_pretrained(model, local_files_only=True),
                                 args.out, args.labels_out, requested_k=args.k, split=args.split, seed=args.seed,
                                 expected_rows=args.expected_rows, evidence=evidence, tokenizer_pins=pins)
    print(json.dumps({'status': 'PASS', 'retriever': 'tiger', 'n_questions': result['n_questions'],
                      'native': str(Path(args.out).resolve()), 'labels': str(Path(args.labels_out).resolve())}))


if __name__ == '__main__': main()
