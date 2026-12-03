#!/usr/bin/env python3
"""Build full-author-split, GT-blind exact-item SASRec transfer A/C inputs."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'vendor/decider')]
from decider_usersim.amazon_natural_rerank import digest, require
from decider_usersim.sidreasoner_sasrec_transfer_rerank import (
    LABEL_SCHEMA, TRANSFER_SCHEMA, TransferDataset, atomic, catalog_index, write_cache, write_labels,
)

SASREC_SOURCES = ('src/decider_usersim/sidreasoner_sasrec.py',
    'scripts/train_sidreasoner_sasrec_transfer.py', 'src/decider_usersim/amazon_sasrec_v2.py',
    'src/decider_usersim/sidreasoner_tiger.py')


def rows(path):
    with Path(path).open() as handle:
        for line in handle: yield json.loads(line)


def verify_ranking_export(rankings, queries, catalog):
    """Bind natural pools to a sealed validation-only SASRec selection."""
    directory = rankings.parent; marker_path = directory/'COMPLETE'
    marker = json.loads(marker_path.read_text())
    require(marker.get('status') == 'PASS'
            and marker.get('schema') == 'sidreasoner_sasrec_transfer_v1_ranking_seal'
            and set(marker.get('files_sha256', {})) == {'rankings.jsonl', 'metrics.json', 'manifest.json'},
            'SASRec natural ranking must finish and seal first')
    for name, expected in marker['files_sha256'].items():
        path = (directory/name).resolve()
        require(path.is_relative_to(directory) and digest(path) == expected, 'Natural SASRec ranking seal changed')
    require(rankings.name == 'rankings.jsonl', 'Unexpected natural ranking filename')
    manifest = json.loads((directory/'manifest.json').read_text())
    require(manifest.get('schema') == 'sidreasoner_sasrec_transfer_v1_ranking'
            and manifest.get('status') == 'PASS' and manifest.get('ranking_unit') == 'exact author item ID'
            and manifest.get('k') == 10 and manifest.get('full_catalog') is True
            and manifest.get('seen_filter') is False and manifest.get('gt_injection') is False,
            'Ranking is not unchanged, unfiltered natural full-catalog SASRec Top-10')
    require(Path(manifest['queries_path']).resolve() == queries and manifest.get('queries_sha256') == digest(queries)
            and Path(manifest['catalog_path']).resolve() == catalog and manifest.get('catalog_sha256') == digest(catalog),
            'SASRec export and native queries/catalog differ')
    first = next(rows(queries))
    require(manifest.get('domain') == first['domain'] and manifest.get('split') == first['split']
            and manifest.get('n_questions') == sum(1 for _ in rows(queries)), 'SASRec export official cohort differs')
    selection_path = directory.parent/'selection.json'
    require(digest(selection_path) == manifest.get('selection_sha256'), 'SASRec validation selection changed')
    selection = json.loads(selection_path.read_text())
    require(selection.get('schema') == 'sidreasoner_sasrec_transfer_v1_selection'
            and selection.get('status') == 'PASS' and selection.get('test_labels_used_for_selection') is False
            and selection.get('selected_checkpoint') == manifest.get('selected_checkpoint'),
            'Natural SASRec pool lacks a sealed validation-only checkpoint selection')
    checkpoint = manifest['selected_checkpoint']; checkpoint_dir = Path(checkpoint['path']).resolve()
    require(digest(checkpoint_dir/'COMPLETE') == checkpoint.get('complete_sha256'), 'Selected SASRec checkpoint seal changed')
    checkpoint_marker = json.loads((checkpoint_dir/'COMPLETE').read_text())
    require(checkpoint_marker.get('schema') == 'sidreasoner_sasrec_transfer_v1_checkpoint'
            and checkpoint_marker.get('status') == 'PASS'
            and checkpoint_marker.get('files_sha256') == checkpoint.get('files_sha256')
            and set(checkpoint.get('files_sha256', {})) == {'model.pt', 'training_state.pt', 'config.json', 'progress.json'},
            'Selected SASRec checkpoint identity is incomplete')
    for name, expected in checkpoint['files_sha256'].items():
        require(digest(checkpoint_dir/name) == expected, 'Selected SASRec checkpoint content changed')
    require(json.loads((checkpoint_dir/'config.json').read_text()) == checkpoint.get('config')
            and json.loads((checkpoint_dir/'progress.json').read_text()) == checkpoint.get('progress'),
            'Selected SASRec checkpoint metadata changed')
    expected_sources = {name: digest(ROOT/name) for name in SASREC_SOURCES}
    require(manifest.get('source_sha256') == expected_sources
            and checkpoint['config'].get('source_sha256') == expected_sources,
            'Selected SASRec source closure changed or is incomplete')
    return {str(path): digest(path) for path in (queries, rankings, catalog, marker_path,
        directory/'manifest.json', selection_path, checkpoint_dir/'COMPLETE')}


def validate_labels(directory, native, labels_source, catalog):
    """A sealed label directory is immutable and must bind these exact labels."""
    directory = Path(directory); manifest = json.loads((directory/'manifest.json').read_text())
    seal = json.loads((directory/'COMPLETE').read_text())
    require(seal.get('status') == 'PASS' and seal.get('manifest_sha256') == digest(directory/'manifest.json')
            and manifest.get('schema') == LABEL_SCHEMA and manifest.get('n_questions') == len(native)
            and manifest.get('native_manifest_sha256') == digest(native.directory/'manifest.json'),
            'Completed independent labels bind another native cohort')
    path = (directory/manifest['labels_file']).resolve()
    require(path.is_relative_to(directory.resolve()) and digest(path) == manifest['labels_sha256'],
            'Completed independent label content changed')
    source = list(rows(labels_source)); actual = list(rows(path)); items = catalog_index(catalog)
    from collections import Counter
    groups = Counter(item['sid'] for item in items.values())
    expected = []
    require(len(source) == len(native), 'Independent supervision omitted official rows')
    for row, label in zip(native.rows, source):
        require(all(row[key] == label[key] for key in ('sample_id', 'domain', 'user_id', 'split')),
                'Independent label source and native identities differ')
        require(label['target_item_id'] in items
                and items[label['target_item_id']]['sid'] == label['target_sid'],
                'Independent label source differs from catalog')
        value = {key: label[key] for key in ('sample_id', 'domain', 'user_id', 'split', 'target_item_id', 'target_sid')}
        value['target_group_size'] = groups[label['target_sid']]; expected.append(value)
    require(actual == expected, 'Completed independent labels differ from requested source')


def build_or_resume(args, queries, rankings, catalog, tokenizer_path, evidence, tokenizer_pins, tokenizer):
    """Resume only verified complete outputs or provably owned partial outputs."""
    require(not Path(args.out).is_symlink()
            and (not args.labels_out or not Path(args.labels_out).is_symlink()),
            'Builder refuses symlink output directories')
    out = Path(args.out).resolve(); labeldir = Path(args.labels_out).resolve() if args.labels_out else None
    protected = [queries.parent, rankings.parent, catalog.parent, tokenizer_path]
    if args.labels_source: protected.append(Path(args.labels_source).resolve().parent)
    for output in (out, labeldir):
        if output is None: continue
        require(all(output != source and not output.is_relative_to(source) and not source.is_relative_to(output)
                    for source in protected), 'Builder output overlaps a protected input directory')
    require(labeldir is None or (out != labeldir and not out.is_relative_to(labeldir)
                and not labeldir.is_relative_to(out)), 'Native and independent label outputs must be disjoint')
    owner = out.with_name(out.name+'.sidreasoner_sasrec_transfer_owner.json')
    receipt = {'schema': 'sidreasoner_sasrec_transfer_builder_owner_v1', 'native_output': str(out),
        'labels_output': str(labeldir) if labeldir else None,
        'transfer_schema': TRANSFER_SCHEMA, 'rank_hint_variant': args.variant, 'permutation_seed': args.seed,
        'source_evidence_sha256': evidence, 'tokenizer_files_sha256': tokenizer_pins,
        'labels_source': str(Path(args.labels_source).resolve()) if args.labels_source else None,
        'labels_source_sha256': digest(args.labels_source) if args.labels_source else None}
    prior_owner = owner.exists()
    if prior_owner:
        require(json.loads(owner.read_text()) == receipt, 'Builder ownership or immutable source identity changed')
    for output in (out, labeldir):
        if output is None or not output.exists(): continue
        require(args.resume, 'Existing builder output requires --resume')
        require(output.is_dir() and not output.is_symlink(), 'Builder output must be an ordinary directory')
        if not (output/'COMPLETE').exists():
            require(prior_owner, 'Refuse to quarantine an unowned incomplete builder output')
    catalog_rows = json.loads(catalog.read_text()); native = None
    if (out/'COMPLETE').exists():
        native = TransferDataset(out); manifest = native.manifest
        require(manifest.get('rank_hint_variant') == args.variant
                and manifest.get('permutation_seed') == args.seed
                and manifest.get('source_evidence_sha256') == evidence
                and manifest.get('tokenizer_files_sha256') == tokenizer_pins
                and manifest.get('full_official_split') is True,
                'Completed native cache differs from requested immutable builder inputs')
        if labeldir is not None and (labeldir/'COMPLETE').exists():
            validate_labels(labeldir, native, args.labels_source, catalog_rows)
    elif labeldir is not None and labeldir.exists():
        require(prior_owner, 'Refuse to adopt independent labels without a verified native cache')
    # Validate existing complete evidence before claiming an output is ours.
    if not prior_owner:
        owner.parent.mkdir(parents=True, exist_ok=True); atomic(owner, receipt)
    # Never quarantine a COMPLETE directory, even if validation later fails.
    for output in (out, labeldir):
        if output is not None and output.exists() and not (output/'COMPLETE').exists():
            output.rename(output.with_name(output.name+f'.interrupted.{time.time_ns()}'))
    if native is None:
        manifest = write_cache(rows(queries), rows(rankings), catalog_rows, tokenizer,
            out, variant=args.variant, seed=args.seed, evidence=evidence, tokenizer_pins=tokenizer_pins)
        native = TransferDataset(out)
    if labeldir is not None:
        if labeldir.exists(): validate_labels(labeldir, native, args.labels_source, catalog_rows)
        else: write_labels(rows(args.labels_source), catalog_rows, out, labeldir)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('rankings', 'tokenizer', 'out'):
        parser.add_argument('--'+key, required=True)
    for key in ('data', 'queries', 'catalog'):
        parser.add_argument('--'+key)
    parser.add_argument('--split', choices=('validation', 'test'))
    parser.add_argument('--variant', choices=('A', 'C'), required=True)
    parser.add_argument('--labels-source'); parser.add_argument('--labels-out')
    parser.add_argument('--seed', type=int, default=20261020)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.data:
        require(args.split and not args.queries and not args.catalog and not args.labels_source,
                'Use data/split or explicit query/catalog paths, never both')
        data = Path(args.data).resolve()
        args.queries = str(data/f'queries_{args.split}.jsonl'); args.catalog = str(data/'catalog.json')
        if args.labels_out: args.labels_source = str(data/f'{args.split}.jsonl')
    require(args.queries and args.catalog, 'Supply --data/--split or --queries/--catalog')
    require(bool(args.labels_source) == bool(args.labels_out), 'Supply labels-source and labels-out together')
    queries, rankings, catalog, tokenizer = map(lambda value: Path(value).resolve(),
        (args.queries, args.rankings, args.catalog, args.tokenizer))
    if rankings.is_dir(): rankings = rankings/'rankings.jsonl'
    evidence = verify_ranking_export(rankings, queries, catalog)
    for name in ('scripts/build_sidreasoner_sasrec_transfer_native.py',
            'src/decider_usersim/sidreasoner_sasrec_transfer_rerank.py',
            'src/decider_usersim/sidreasoner_rerank.py', 'src/decider_usersim/amazon_natural_rerank.py',
            'vendor/decider/decider/prompt.py'):
        evidence[str(ROOT/name)] = digest(ROOT/name)
    from transformers import AutoTokenizer
    manifest = build_or_resume(args, queries, rankings, catalog, tokenizer, evidence,
        {name: digest(tokenizer/name) for name in ('tokenizer.json', 'tokenizer_config.json')},
        AutoTokenizer.from_pretrained(tokenizer, local_files_only=True))
    print(json.dumps({'status': 'PASS', 'n_questions': manifest['n_questions'],
        'variant': args.variant, 'out': args.out}), flush=True)


if __name__ == '__main__': main()
