#!/usr/bin/env python3
"""Frozen cumulative-epoch4 TIGER-RL reranking of LETTER collision-v2 pools.

Inference never opens supervision; a separate CPU command joins labels only
after every official query has a sealed, joint ten-option probability vector.
"""
import argparse
from datetime import datetime
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src'), str(ROOT/'vendor/decider')]
from decider_usersim.amazon_natural_rerank import (
    canonical, digest, inference_collate, prediction_record, require,
)
from decider_usersim.sidreasoner_multi_retriever_rerank import (
    COUNTS, LABEL_SCHEMA, TRANSFER_SCHEMA, TransferDataset, atomic, exact_item_metrics, paired_retriever_bootstrap,
)
from evaluate_decider_amazon_natural_rerank import read_journal, validate_loading
import evaluate_decider_benchmarks as common
import evaluate_sidreasoner_tiger_prior_c_extension as extension
from build_sidreasoner_letter_collision_v2_native import training_sources, REVISION
from decider_usersim.sidreasoner_multi_retriever_rerank import RETRIEVERS

SCHEMA = 'sidreasoner_letter_collision_v2_tiger_rl_epoch4_transfer_probability_v1'
SOURCES = tuple(sorted(set((*extension.SOURCES,
    'scripts/build_sidreasoner_letter_collision_v2_native.py',
    'scripts/evaluate_sidreasoner_letter_collision_v2.py',
    'src/decider_usersim/sidreasoner_multi_retriever_rerank.py'))))
OWNED_OUTPUT = None


def read(path): return json.loads(Path(path).read_text())
def rows(path): return [json.loads(line) for line in Path(path).read_text().splitlines()]


def verified_dataset(directory, domain, variant):
    data = TransferDataset(directory)
    require(data.manifest.get('domain') == domain and data.manifest.get('rank_hint_variant') == variant
            and data.manifest.get('full_official_split') is True
            and len(data) == COUNTS[domain][data.manifest['split']],
            'Transfer requires this entire official domain split and A/C variant')
    require(data.manifest.get('retrieval_model') == 'letter', 'Collision-v2 inference accepts only LETTER')
    evidence = data.manifest.get('source_evidence_sha256', {})
    pins = {str(ROOT/name): expected for name, expected in training_sources('letter').items()}
    pins.update({str(ROOT/name): digest(ROOT/name) for name in (
        'scripts/build_sidreasoner_letter_collision_v2_native.py',
        'scripts/evaluate_sidreasoner_letter_collision_v2.py')})
    require(all(evidence.get(name) == expected for name, expected in pins.items()),
            'Native cache does not bind the LETTER collision-v2 implementation')
    for name, expected in evidence.items():
        require(Path(name).is_absolute() and digest(Path(name)) == expected,
                'LETTER collision-v2 native provenance changed')
    return data


def measured_policy(model, adapter, model_lock, domain):
    # This independently verifies the exact epoch3 parent, complete epoch4,
    # all 372 tensors, original SFT reference, source identities and pinned v8.
    return extension.measured_model(model, adapter, model_lock, domain, 4, 'tiltsoft')


def audit_evaluation(out, dataset=None):
    out = Path(out).resolve(); cfg = read(out/'run_config.json'); done = read(out/'COMPLETE')
    require(cfg.get('schema') == SCHEMA and cfg.get('variant') in ('A', 'C')
            and cfg.get('world_size') == 1 and len(cfg.get('physical_devices', [])) == 1
            and type(cfg['physical_devices'][0]) is int and cfg['physical_devices'][0] >= 0
            and cfg.get('temperature') == 1. and cfg.get('requested_k') == 10
            and cfg.get('candidate_unit') == 'exact_catalog_item'
            and cfg.get('retrieval_model') == 'letter'
            and cfg.get('implementation_revision') == REVISION
            and cfg.get('candidate_pool_unchanged') is True
            and cfg.get('single_joint_softmax_per_query') is True
            and cfg.get('metric_supervision_not_read') is True,
            'Invalid sealed exact-item transfer protocol')
    data = dataset or verified_dataset(cfg['data'], cfg['domain'], cfg['variant'])
    require(data.directory == Path(cfg['data']).resolve()
            and cfg['data_manifest_sha256'] == digest(data.directory/'manifest.json')
            and cfg['data_complete_sha256'] == digest(data.directory/'COMPLETE')
            and cfg['n_questions'] == len(data) and cfg['split'] == data.manifest['split']
            and cfg['retrieval_model'] == data.manifest['retrieval_model']
            and done.get('status') == 'PASS' and done.get('n_questions') == len(data)
            and done.get('config_sha256') == common.json_hash(cfg),
            'Completion binds another cache/config/cohort')
    require(not any((out/name).exists() for name in ('FAILED.json', 'STOPPED.json')),
            'Unresolved inference failure/stop')
    names = {'run_config.json', 'predictions.jsonl', 'predictions.journal.jsonl',
             'predictions.journal.COMPLETE.json', 'loading_info.json'}
    require(set(done.get('files_sha256', {})) == names, 'Completion omitted inference evidence')
    for name, expected in done['files_sha256'].items():
        require(digest(out/name) == expected, 'Sealed inference evidence changed')
    require(set(cfg.get('source_sha256', {})) == set(SOURCES), 'Inference source closure changed')
    for name, expected in cfg['source_sha256'].items():
        require(digest(ROOT/name) == expected, 'Frozen transfer source changed')
    base, adapter, metadata = measured_policy(cfg['base']['path'], cfg['adapter']['path'],
        cfg['base']['model_lock_path'], cfg['domain'])
    require(base == cfg['base'] and adapter == cfg['adapter']
            and metadata == cfg['training_policy'], 'Measured domain epoch4 policy changed')
    validate_loading(read(out/'loading_info.json'))
    expected = dict(enumerate(data.rows)); journal = out/'predictions.journal.jsonl'
    part = read(out/'predictions.journal.COMPLETE.json')
    require(part.get('config_sha256') == common.json_hash(cfg) and part.get('sha256') == digest(journal)
            and part.get('n_questions') == len(data), 'Journal seal differs')
    restored = read_journal(journal, expected)
    require(set(restored) == set(expected), 'Prediction journal omitted official queries')
    predictions = rows(out/'predictions.jsonl')
    require(predictions == [restored[i] for i in expected], 'Published predictions differ from joint journal')
    return cfg, predictions


def infer(args):
    global OWNED_OUTPUT
    require(args.device >= 0 and int(os.environ.get('WORLD_SIZE', '1')) == 1
            and int(os.environ.get('RANK', '0')) == 0, 'One process on one reserved GPU required')
    require(args.prepare_only or os.environ.get('CUDA_VISIBLE_DEVICES') == str(args.device),
            'CUDA_VISIBLE_DEVICES must select exactly the requested physical GPU')
    require(args.micro_max_rows > 0 and args.micro_max_tokens >= 10048,
            'Microbatch must accommodate a complete maximum-length input')
    out, data, model, adapter = map(lambda value: Path(value).resolve(),
        (args.out, args.data, args.model, args.adapter))
    require(all(out != path and not out.is_relative_to(path) and not path.is_relative_to(out)
        for path in (data, model, adapter)), 'Output overlaps immutable native/model/checkpoint')
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); OWNED_OUTPUT = out
        if args.resume:
            for name in ('FAILED.json', 'STOPPED.json'):
                path = out/name
                if path.exists(): path.rename(path.with_name(path.name+f'.previous.{time.time_ns()}'))
        stop = [False]
        for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, lambda *_: stop.__setitem__(0, True))
        dataset = verified_dataset(data, args.domain, args.variant)
        base, identity, metadata = measured_policy(model, adapter, args.model_lock, args.domain)
        for name, expected in dataset.manifest['tokenizer_files_sha256'].items():
            require(digest(model/name) == expected, 'Cache tokenizer differs from pinned v8 base')
        cfg = {'schema': SCHEMA, 'domain': args.domain, 'variant': args.variant,
            'base': base, 'adapter': identity, 'training_policy': metadata,
            'implementation_revision': REVISION,
            'data': str(data), 'data_manifest_sha256': digest(data/'manifest.json'),
            'data_complete_sha256': digest(data/'COMPLETE'), 'n_questions': len(dataset),
            'split': dataset.manifest['split'], 'world_size': 1, 'physical_devices': [args.device],
            'requested_k': 10, 'temperature': 1., 'max_length': 10000, 'precision': 'bf16',
            'retrieval_model': dataset.manifest['retrieval_model'], 'candidate_unit': 'exact_catalog_item',
            'rank_hint_provenance': dataset.manifest['retrieval_model'] + ' retrieval ranks only' if args.variant == 'A' else 'none',
            'single_joint_softmax_per_query': True, 'candidate_pool_unchanged': True,
            'metric_supervision_not_read': True, 'score_fusion': False,
            'micro_max_rows': args.micro_max_rows, 'micro_max_tokens': args.micro_max_tokens,
            'source_sha256': {name: digest(ROOT/name) for name in SOURCES},
            'packages': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'peft', 'numpy')}}
        fingerprint = common.json_hash(cfg)
        if (out/'run_config.json').exists():
            require(read(out/'run_config.json') == cfg and (args.resume or args.prepare_only),
                    'Resume requires identical configuration')
        else:
            require(not args.resume, 'No existing inference configuration to resume')
            atomic(out/'run_config.json', cfg)
        if args.prepare_only:
            atomic(out/'PREPARED', {'status': 'PASS', 'config_sha256': fingerprint, 'gpu_started': False}); return
        if (out/'COMPLETE').exists():
            require(args.resume, 'Scoring is already complete'); audit_evaluation(out, dataset); return
        import torch
        from decider_usersim.runtime import microbatches
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'CUDA BF16 required')
        torch.cuda.set_device(0); device = torch.device('cuda', 0)
        policy, loading = common.load_model(model, adapter); validate_loading(loading); policy.to(device).eval()
        require(all(not parameter.requires_grad for parameter in policy.parameters()), 'Inference model must be frozen')
        atomic(out/'loading_info.json', loading)
        expected = dict(enumerate(dataset.rows)); journal = out/'predictions.journal.jsonl'
        require(args.resume or not journal.exists(), 'Existing prediction journal requires --resume')
        restored = read_journal(journal, expected, repair_tail=args.resume)
        batches = microbatches([i for i in expected if i not in restored], dataset.lengths,
            args.micro_max_rows, args.micro_max_tokens)
        with journal.open('ab') as stream:
            def score(indices):
                if stop[0]: raise KeyboardInterrupt('Transfer inference safely stopped at a complete microbatch')
                try:
                    batch = {key: value.to(device) for key, value in inference_collate(
                        [dataset[i] for i in indices], policy.tok.pad_token_id).items()}
                    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                        logits = policy(batch).float()
                    logits, probabilities = extension.joint_distribution(logits, len(indices))
                    scored = [(i, logits[j].cpu().tolist(), probabilities[j].cpu().tolist()) for j, i in enumerate(indices)]
                except torch.cuda.OutOfMemoryError:
                    require(len(indices) > 1, 'One full ten-option query cannot fit the reserved GPU')
                    if 'batch' in locals(): del batch
                    if 'logits' in locals(): del logits
                    if 'probabilities' in locals(): del probabilities
                    torch.cuda.empty_cache(); middle = len(indices)//2
                    score(indices[:middle]); score(indices[middle:]); return
                for index, logits, probs in scored:
                    stream.write(canonical(prediction_record(expected[index], logits, probs))+b'\n')
                stream.flush(); os.fsync(stream.fileno())
            completed = len(restored)
            for indices in batches:
                score(indices); completed += len(indices)
                progress = {'time': datetime.now().astimezone().isoformat(), 'domain': args.domain,
                    'variant': args.variant, 'split': cfg['split'], 'completed': completed, 'total': len(dataset)}
                atomic(out/'status.json', progress); print(json.dumps(progress), flush=True)
        restored = read_journal(journal, expected)
        require(set(restored) == set(expected), 'Scoring omitted official queries')
        atomic(out/'predictions.journal.COMPLETE.json', {'config_sha256': fingerprint,
            'sha256': digest(journal), 'n_questions': len(dataset)})
        with (out/'predictions.jsonl').open('wb') as stream:
            for index in expected: stream.write(canonical(restored[index])+b'\n')
        names = ('run_config.json', 'predictions.jsonl', 'predictions.journal.jsonl',
                 'predictions.journal.COMPLETE.json', 'loading_info.json')
        atomic(out/'COMPLETE', {'status': 'PASS', 'config_sha256': fingerprint, 'n_questions': len(dataset),
            'files_sha256': {name: digest(out/name) for name in names}})
        audit_evaluation(out, dataset)


def metrics(args):
    cfg, predictions = audit_evaluation(args.evaluation)
    labeldir = Path(args.labels).resolve(); manifest = read(labeldir/'manifest.json'); seal = read(labeldir/'COMPLETE')
    require(seal.get('status') == 'PASS' and seal.get('manifest_sha256') == digest(labeldir/'manifest.json')
            and manifest.get('schema') == LABEL_SCHEMA and manifest.get('n_questions') == cfg['n_questions']
            and manifest.get('native_manifest_sha256') == cfg['data_manifest_sha256'],
            'Independent exact-item labels bind another cohort')
    path = (labeldir/manifest['labels_file']).resolve()
    require(path.is_relative_to(labeldir) and digest(path) == manifest['labels_sha256'], 'Separate supervision changed')
    result = exact_item_metrics(predictions, rows(path)); per_query = result.pop('per_query')
    result.update(status='PASS', domain=cfg['domain'], split=cfg['split'], variant=cfg['variant'],
        rank_hint_variant=cfg['variant'], implementation_revision=REVISION,
        n_questions=cfg['n_questions'], retriever_model=cfg['retrieval_model'], policy='domain TIGER-trained tiltsoft cumulative epoch4',
        metric_unit='exact_catalog_item_id', historical_tiger_sid_group_metrics_not_directly_comparable=True,
        user_paired_bootstrap=paired_retriever_bootstrap(per_query, resamples=args.bootstrap_resamples, seed=args.seed),
        evaluation_complete_sha256=digest(Path(args.evaluation)/'COMPLETE'),
        labels_manifest_sha256=digest(labeldir/'manifest.json'))
    out = Path(args.out).resolve(); require(not out.exists(), 'Refuse overwriting sealed transfer metrics'); out.mkdir(parents=True)
    atomic(out/'metrics.json', result)
    with (out/'per_query.jsonl').open('wb') as stream:
        for row in per_query: stream.write(canonical(row)+b'\n')
    atomic(out/'COMPLETE', {'status': 'PASS', 'files_sha256': {name: digest(out/name)
        for name in ('metrics.json', 'per_query.jsonl')}})
    print(json.dumps(result), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest='command', required=True)
    infer_parser = sub.add_parser('infer')
    for key in ('data', 'adapter', 'model', 'model-lock', 'out', 'domain'):
        infer_parser.add_argument('--'+key, required=True)
    infer_parser.add_argument('--variant', choices=('A', 'C'), required=True)
    infer_parser.add_argument('--device', type=int, default=0)
    infer_parser.add_argument('--micro-max-rows', type=int, default=24)
    infer_parser.add_argument('--micro-max-tokens', type=int, default=49152)
    for key in ('prepare-only', 'resume'): infer_parser.add_argument('--'+key, action='store_true')
    audit_parser = sub.add_parser('audit'); audit_parser.add_argument('--out', required=True)
    metric_parser = sub.add_parser('metrics')
    for key in ('evaluation', 'labels', 'out'): metric_parser.add_argument('--'+key, required=True)
    metric_parser.add_argument('--bootstrap-resamples', type=int, default=2000)
    metric_parser.add_argument('--seed', type=int, default=20261020)
    return parser.parse_args(argv)


def main(argv=None):
    global OWNED_OUTPUT
    OWNED_OUTPUT = None; args = parse_args(argv)
    if args.command == 'metrics': return metrics(args)
    if args.command == 'audit':
        cfg, _ = audit_evaluation(args.out)
        print(json.dumps({'status': 'PASS', 'n_questions': cfg['n_questions']})); return
    try: infer(args)
    except BaseException as error:
        if OWNED_OUTPUT == Path(args.out).resolve():
            atomic(OWNED_OUTPUT/('STOPPED.json' if isinstance(error, KeyboardInterrupt) else 'FAILED.json'), {'error': repr(error)})
        raise


if __name__ == '__main__': main()
