"""Append original TIGER retrieval ranks to a sealed GT-free natural cache."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
from decider_usersim.amazon_natural_rerank import NaturalRerankDataset, digest, require
from decider_usersim.sidreasoner_rank_hint import SOURCE_FILES, write_rank_hint_cache


def read(path):
    return json.loads(Path(path).read_text())


def validated_author_data(directory, baseline, domain):
    directory = Path(directory).resolve()
    manifest, seal = read(directory / 'manifest.json'), read(directory / 'COMPLETE')
    require(manifest.get('schema') == 'sidreasoner_tiger_data_v1'
            and manifest.get('status') == seal.get('status') == 'PASS'
            and seal.get('manifest_sha256') == digest(directory / 'manifest.json')
            and manifest.get('domain') == domain and manifest.get('split_rows_unchanged') is True
            and manifest.get('author_sids_unchanged') is True and manifest.get('smoke') is False,
            'Invalid immutable author data seal')
    split = baseline.manifest['split']
    require(split in ('validation', 'test'), 'Rank-hint ablation is validation/test inference only')
    query_name = 'queries_' + split + '.jsonl'
    for name in (query_name, 'catalog.json'):
        spec = manifest['files'][name]
        require((directory / name).stat().st_size == spec['bytes']
                and digest(directory / name) == spec['sha256'] == seal['files_sha256'][name],
                'Author GT-free query or catalog changed')
    require(manifest['counts'][split] == len(baseline), 'Original split coverage changed')
    queries = [json.loads(line) for line in (directory / query_name).read_text().splitlines()]
    evidence = {name: digest(directory / name)
                for name in ('manifest.json', 'COMPLETE', query_name, 'catalog.json')}
    return queries, read(directory / 'catalog.json'), evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'author-data', 'model', 'out', 'domain'):
        parser.add_argument('--' + key, required=True)
    args = parser.parse_args(argv)
    baseline = NaturalRerankDataset(args.data)
    queries, catalog, evidence = validated_author_data(args.author_data, baseline, args.domain)
    model = Path(args.model).resolve()
    pins = {name: digest(model / name) for name in ('tokenizer.json', 'tokenizer_config.json')}
    require(pins == baseline.manifest['tokenizer_files_sha256'], 'Tokenizer files changed')
    from transformers import AutoTokenizer
    manifest = write_rank_hint_cache(baseline, queries, catalog,
        AutoTokenizer.from_pretrained(model, local_files_only=True), args.out,
        domain=args.domain, author_evidence=evidence, tokenizer_pins=pins,
        source_sha256={name: digest(ROOT / name) for name in SOURCE_FILES})
    print(json.dumps({'status': 'PASS', 'n_questions': manifest['n_questions'],
        'out': args.out, 'baseline_native_manifest_sha256': manifest['baseline_native_manifest_sha256'],
        'manifest_sha256': digest(Path(args.out) / 'manifest.json')}, sort_keys=True))


if __name__ == '__main__':
    main()
