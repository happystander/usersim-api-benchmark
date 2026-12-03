#!/usr/bin/env python3
"""Build GT-blind LETTER collision-v2 exact-item A/C reranking inputs."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src'), str(ROOT/'vendor/decider')]
from decider_usersim.amazon_natural_rerank import digest, require
from decider_usersim.sidreasoner_multi_retriever_rerank import (
    LABEL_SCHEMA, TRANSFER_SCHEMA, TransferDataset, atomic, catalog_index, write_cache, write_labels,
)

REVISION = 'letter_collision_v2'


def driver_for(model):
    require(model == 'letter', 'Collision-v2 builder accepts only LETTER')
    import train_sidreasoner_letter_collision_v2 as driver
    return driver


def training_sources(model):
    return driver_for(model).source_identity(ROOT)


def rows(path):
    with Path(path).open() as handle:
        for line in handle: yield json.loads(line)


def verify_ranking_export(rankings, queries, catalog, expected_model=None):
    """Bind real-item natural pools to validation-only selection and train sources."""
    directory = rankings.parent
    require(rankings.name == 'rankings.jsonl', 'Unexpected natural ranking filename')
    manifest = json.loads((directory/'manifest.json').read_text())
    model = manifest.get('retriever_model')
    require(model == 'letter' and manifest.get('implementation_revision') == REVISION,
            'Ranking is not a LETTER collision-v2 export')
    require(expected_model is None or model == expected_model, 'Ranking belongs to another retriever')
    driver = driver_for(model)
    marker = json.loads((directory/'COMPLETE').read_text())
    require(marker.get('status') == 'PASS'
            and marker.get('schema') == 'sidreasoner_multi_retriever_v1_ranking_seal'
            and set(marker.get('files_sha256', {})) == {'rankings.jsonl', 'metrics.json', 'manifest.json'},
            'Natural ranking must finish and seal first')
    for name, expected in marker['files_sha256'].items():
        path = (directory/name).resolve()
        require(path.is_relative_to(directory) and digest(path) == expected, 'Natural ranking content changed')
    require(manifest.get('schema') == 'sidreasoner_multi_retriever_v1_ranking'
            and manifest.get('status') == 'PASS' and manifest.get('ranking_unit') == 'exact author item ID'
            and manifest.get('k') == 10 and manifest.get('full_catalog') is True
            and manifest.get('seen_filter') is False and manifest.get('gt_injection') is False,
            'Expected unfiltered natural full-catalog item-exact Top-10')
    require(Path(manifest['queries_path']).resolve() == queries and manifest.get('queries_sha256') == digest(queries)
            and Path(manifest['catalog_path']).resolve() == catalog and manifest.get('catalog_sha256') == digest(catalog),
            'Export and native author queries/catalog differ')
    first = next(rows(queries))
    require(manifest.get('domain') == first['domain'] and manifest.get('split') == first['split']
            and manifest.get('n_questions') == sum(1 for _ in rows(queries)), 'Export official cohort differs')
    selection_path = directory.parent/'selection.json'
    require(digest(selection_path) == manifest.get('selection_sha256'), 'Validation selection changed')
    selection = json.loads(selection_path.read_text())
    require(selection.get('schema') == 'sidreasoner_multi_retriever_v1_selection'
            and selection.get('status') == 'PASS' and selection.get('test_labels_used_for_selection') is False
            and selection.get('retriever_model') == model
            and selection.get('implementation_revision') == REVISION
            and selection.get('selected_checkpoint') == manifest.get('selected_checkpoint'),
            'Natural pool lacks a sealed validation-only checkpoint selection')
    parent_seal = json.loads((directory.parent/'COMPLETE').read_text())
    require(parent_seal.get('status') == 'PASS'
            and parent_seal.get('schema') == 'sidreasoner_multi_retriever_v1_export'
            and parent_seal.get('selection_sha256') == digest(selection_path)
            and set(parent_seal.get('split_complete_sha256', {})) == {'validation', 'test'}
            and parent_seal['split_complete_sha256'].get(manifest['split']) == digest(directory/'COMPLETE'),
            'Export completion does not bind this selection and split')
    # Verify fitting and choice without opening validation/test label payloads.
    trial_results = []
    for path, expected in selection['trial_results'].items():
        require(digest(Path(path)/'trial_result.json') == expected, 'Selected trial result changed')
        result = driver.verify_trial(path)
        require(result['retriever_model'] == model, 'Selection mixes retriever architectures')
        trial_results.append(result)
    require(len(trial_results) == 2 and {r['trial'] for r in trial_results} == {'lr1e3', 'lr3e4'},
            'Selection must include the two predeclared learning rates')
    trial_order = {'lr1e3': 0, 'lr3e4': 1}
    winner = min(trial_results, key=lambda r: (-r['best_validation_ndcg_at_10'], trial_order[r['trial']]))
    require(selection['selected_trial'] == winner['trial']
            and selection['selected_epoch'] == winner['best_epoch']
            and selection['selected_checkpoint'] == winner['best_checkpoint'],
            'Selection is not the validation-only winner')
    sources = training_sources(model)
    require(manifest.get('source_sha256') == sources
            and selection['selected_checkpoint']['config'].get('source_sha256') == sources,
            'Retrieval source closure changed')
    return {str(path): digest(path) for path in (queries, rankings, catalog, directory/'COMPLETE',
        directory/'manifest.json', selection_path, directory.parent/'COMPLETE')} | {
        str(ROOT/name): expected for name, expected in sources.items()}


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
    owner = out.with_name(out.name+'.sidreasoner_letter_collision_v2_transfer_owner.json')
    receipt = {'schema': 'sidreasoner_letter_collision_v2_transfer_builder_owner_v1', 'native_output': str(out),
        'labels_output': str(labeldir) if labeldir else None, 'retriever_model': args.retriever,
        'implementation_revision': REVISION,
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
        require(manifest.get('retrieval_model') == args.retriever
                and manifest.get('rank_hint_variant') == args.variant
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
    parser.add_argument('--retriever', choices=('letter',), required=True)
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
    evidence = verify_ranking_export(rankings, queries, catalog, args.retriever)
    for name in ('scripts/build_sidreasoner_letter_collision_v2_native.py',
            'scripts/evaluate_sidreasoner_letter_collision_v2.py',
            'src/decider_usersim/sidreasoner_multi_retriever_rerank.py',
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
