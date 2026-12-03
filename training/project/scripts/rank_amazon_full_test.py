#!/usr/bin/env python3
"""Frozen TIGER/SASRec retrieval on every explicitly sealed full-test chunk.

Models and their original fit corpus remain unchanged. New query cohorts bind
that exact fit identity through an explicit bridge; metric labels are not read.
Three ranks score independent shards without NCCL and publish each chunk early.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
import torch
from decider_usersim import amazon_sasrec_v2 as sas
import amazon_tiger_four_gpu_runtime as tiger

SOURCES = ('scripts/rank_amazon_full_test.py', 'scripts/amazon_tiger_four_gpu_runtime.py',
           'src/decider_usersim/amazon_tiger.py', 'src/decider_usersim/amazon_sasrec_v2.py')
STOP = False


def source_identity(): return {name: tiger.digest(ROOT / name) for name in SOURCES}


def selected_checkpoint(selection, retriever, domain):
    selected = tiger.read(selection)
    schema = {'tiger': 'amazon_tiger_migrated_val_selected_models_v1',
              'sasrec': 'amazon_sasrec_v2_val_selected_models_v1'}[retriever]
    tiger.require(selected['status'] == 'PASS' and selected['schema'] == schema
        and selected['test_used_for_selection'] is False, 'Only the frozen validation-selected endpoints are authorized')
    row = selected['domains'][domain]
    directory = tiger.historical_path(row['checkpoint'])
    identity = (tiger if retriever == 'tiger' else sas).checkpoint_identity(directory)
    if row.get('best_checkpoint_complete_sha256'):
        tiger.require(identity['complete_sha256'] == row['best_checkpoint_complete_sha256'], 'Selected checkpoint seal changed')
    tiger.require(identity['config']['domain'] == domain, 'Selected checkpoint belongs to another domain')
    return identity


def training_sources(identity):
    tiger.require(bool(identity['config'].get('source_sha256')), 'Missing sealed training source identity')
    archived = Path(identity['path']).is_relative_to(tiger.ARCHIVE_ROOT.resolve())
    sources = {}
    for name, sha in identity['config']['source_sha256'].items():
        path = tiger.historical_path(name, force=archived) if Path(name).is_absolute() else (tiger.ARCHIVE_ROOT if archived else ROOT) / name
        tiger.require(tiger.digest(path) == sha, 'Frozen training source changed: ' + str(path))
        sources[str(path.resolve())] = sha
    return sources


def seal_allowlist(args):
    records = {}
    for retriever in ('tiger', 'sasrec'):
        selection = Path(getattr(args, retriever + '_selection')).resolve()
        selected = tiger.read(selection)
        for domain in sorted(selected['domains']):
            identity = selected_checkpoint(selection, retriever, domain)
            tiger.require(args.smoke or not identity['config'].get('smoke'), 'A smoke weight cannot enter production allowlist')
            if retriever == 'tiger' and not args.smoke:
                tiger.require(identity['progress']['epoch'] == {'amazon_industrial': 6, 'amazon_games': 18, 'amazon_office': 38}[domain],
                              'Full testing must reuse the authorized I6/G18/O38 TIGER endpoints')
            records[retriever + ':' + domain] = {'retriever': retriever, 'domain': domain, 'checkpoint': identity,
                'selection': {'path': str(selection), 'sha256': tiger.digest(selection)},
                'training_source_files_sha256': training_sources(identity)}
    result = {'schema': 'amazon_full_test_checkpoint_allowlist_v1', 'status': 'PASS',
              'smoke': args.smoke, 'checkpoints': records, 'new_training_performed': False}
    out = Path(args.out).resolve()
    if out.exists(): tiger.require(tiger.read(out) == result, 'Cannot change a frozen checkpoint allowlist')
    else: tiger.atomic_json(out, result)
    return result


def verify_allowlist(path, selection, retriever, domain, *, smoke=False):
    allow = tiger.read(path)
    tiger.require(allow['status'] == 'PASS' and allow['schema'] == 'amazon_full_test_checkpoint_allowlist_v1'
        and allow['new_training_performed'] is False and (smoke or allow.get('smoke') is False), 'Invalid full-test model allowlist')
    record = allow['checkpoints'][retriever + ':' + domain]
    identity = selected_checkpoint(selection, retriever, domain)
    tiger.require(record['retriever'] == retriever and record['domain'] == domain
        and record['checkpoint'] == identity
        and record['selection'] == {'path': str(Path(selection).resolve()), 'sha256': tiger.digest(selection)}
        and record['training_source_files_sha256'] == training_sources(identity), 'Full-test weight/source allowlist changed')
    return identity


def full_chunks(directory, fit_identity):
    directory = Path(directory).resolve(); manifest_path = directory / 'manifest.json'
    manifest, complete = tiger.read(manifest_path), tiger.read(directory / 'COMPLETE')
    tiger.require(manifest['schema'] == 'amazon_full_test_domain_v1' and manifest['status'] == complete['status'] == 'PASS'
        and complete['manifest_sha256'] == tiger.digest(manifest_path)
        and tiger.identity_equal(manifest['original_fit_identity'], fit_identity)
        and manifest.get('all_queries_preserved') is True and manifest.get('gt_injection') is False,
        'The new full-test cohort must explicitly bind the unchanged original fit corpus')
    chunks, cursor = [], 0
    for spec in manifest['chunks']:
        path = Path(spec['directory']).resolve()
        tiger.require(path.is_relative_to(directory / 'chunks') and path.name.startswith('chunk_')
            and spec['start_index'] == cursor and spec['n_questions'] > 0
            and tiger.digest(path / 'manifest.json') == spec['manifest_sha256']
            and tiger.digest(path / 'COMPLETE') == spec['complete_sha256'], 'Full-test chunk index/seal changed')
        chunks.append((path, spec)); cursor += spec['n_questions']
    tiger.require(cursor == manifest['n_questions'] and bool(chunks), 'Full-test chunks omit queries')
    return manifest, chunks


def load_queries(directory, spec, corpus):
    manifest = tiger.read(directory / 'manifest.json'); marker = tiger.read(directory / 'COMPLETE')
    path = directory / 'queries_test.jsonl'; query_spec = manifest['files']['queries_test.jsonl']
    tiger.require(manifest['schema'] == 'amazon_full_test_chunk_v1' and manifest['status'] == marker['status'] == 'PASS'
        and marker['manifest_sha256'] == tiger.digest(directory / 'manifest.json')
        and manifest['n_questions'] == spec['n_questions'] and manifest['start_index'] == spec['start_index']
        and tiger.identity_equal(manifest['fit_identity'], corpus['identity'])
        and tiger.digest(path) == query_spec['sha256'] == marker['files_sha256']['queries_test.jsonl']
        and path.stat().st_size == query_spec['bytes'], 'Full-test blind query chunk changed')
    rows, seen = [], set(); vocab = corpus['vocab']['item_to_index']
    for offset, row in enumerate(tiger.json_rows(path)):
        tiger.require(set(row) <= {'sample_id', 'domain', 'user_id', 'history', 'history_item_ids'}
            and isinstance(row['sample_id'], str) and row['sample_id'] not in seen
            and row['domain'] == corpus['manifest']['domain'] == manifest['domain']
            and isinstance(row['history_item_ids'], list), 'Query contains GT/future/duplicate/invalid fields')
        mapped = [vocab[item] for item in row['history_item_ids'] if item in vocab]
        tiger.require('history' not in row or row['history'] == mapped, 'Full-test raw/known history differs from original fit vocab')
        rows.append({**row, 'history': mapped, 'index': spec['start_index'] + offset}); seen.add(row['sample_id'])
    tiger.require(len(rows) == manifest['n_questions'], 'A full-test query was dropped')
    return rows, manifest


def fit_seen(directory):
    result = {}
    for row in tiger.json_rows(Path(directory) / 'train_sequences.jsonl'):
        user = str(row['user_id']); tiger.require(user not in result, 'Duplicate fitted user prefix')
        result[user] = set(row['items'])
    return result


def validate_prediction(record, query, config, corpus):
    items, scores = record['candidate_item_ids'], record['candidate_scores']
    available = len(corpus['pool']) - len(set(query['history']))
    tiger.require(record['index'] == query['index'] and record['sample_id'] == query['sample_id']
        and record['domain'] == query['domain'] and str(record['user_id']) == str(query['user_id'])
        and record['checkpoint_sha256'] == config['checkpoint']['files_sha256']['model.pt']
        and len(items) == len(scores) == min(config['k'], available) and len(items) == len(set(items))
        and all(item in corpus['vocab']['item_to_index'] for item in items)
        and not set(items) & set(query['history_item_ids'])
        and all(isinstance(score, (int, float)) and math.isfinite(score) for score in scores)
        and record['known_history_count'] == len(query['history'])
        and record['history_count'] == len(query['history_item_ids'])
        and record['fitted_catalog_candidate_count'] == available,
        'Invalid or changed full-test ranked query, including empty/short candidate pools')


def journal_prefix(path, assigned, config, corpus, *, repair=False):
    if not path.exists(): return 0
    completed = 0
    with path.open('r+b' if repair else 'rb') as handle:
        while True:
            start = handle.tell(); line = handle.readline()
            if not line: break
            if not line.endswith(b'\n'):
                tiger.require(repair, 'Unterminated completed ranking journal')
                handle.truncate(start); handle.flush(); os.fsync(handle.fileno()); break
            tiger.require(completed < len(assigned), 'Duplicate/excess ranked query')
            validate_prediction(json.loads(line), assigned[completed], config, corpus); completed += 1
    return completed


def audit_completed(directory):
    directory = Path(directory); marker = tiger.read(directory / 'COMPLETE')
    tiger.require(marker['status'] == 'PASS' and marker['ranking_manifest_sha256'] == tiger.digest(directory / 'ranking_manifest.json'),
                  'Incomplete full-test ranking')
    for name, sha in marker['files_sha256'].items():
        path = (directory / name).resolve()
        tiger.require(path.is_relative_to(directory.resolve()) and tiger.digest(path) == sha, 'Completed full-test rank file changed')
    cfg, manifest = tiger.read(directory / 'run_config.json'), tiger.read(directory / 'ranking_manifest.json')
    tiger.require(marker['n_questions'] == manifest['n_questions'] == cfg['n_questions']
        and marker['config_sha256'] == tiger.digest(directory / 'run_config.json'), 'Full-test count/config seal differs')
    return manifest


def config_for_chunk(args, directory, spec, corpus, checkpoint, semantic):
    return {'schema': 'amazon_full_test_rank_configuration_v1', 'retriever': args.retriever,
        'domain': corpus['manifest']['domain'], 'split': 'fulltest', 'original_fit_identity': corpus['identity'],
        'test_data': str(Path(args.test_data).resolve()), 'test_manifest_sha256': tiger.digest(Path(args.test_data) / 'manifest.json'),
        'queries_path': str(directory / 'queries_test.jsonl'), 'queries_sha256': tiger.digest(directory / 'queries_test.jsonl'),
        'query_manifest_sha256': tiger.digest(directory / 'manifest.json'), 'query_complete_sha256': tiger.digest(directory / 'COMPLETE'),
        'start_index': spec['start_index'], 'n_questions': spec['n_questions'], 'chunk_id': directory.name,
        'checkpoint': checkpoint, 'semantic_identity': semantic['identity'] if semantic else None,
        'selection': {'path': str(Path(args.selection).resolve()), 'sha256': tiger.digest(args.selection)},
        'checkpoint_allowlist': {'path': str(Path(args.checkpoint_allowlist).resolve()), 'sha256': tiger.digest(args.checkpoint_allowlist)},
        'world_size': args.world_size, 'physical_devices': [] if args.cpu else [3, 6, 7], 'cpu': args.cpu, 'smoke': args.smoke,
        'k': args.k, 'beam_size': args.beam_size, 'batch_size': args.batch_size,
        'source_sha256': source_identity(), 'metric_supervision_not_read': True,
        'gt_injection': False, 'all_queries_preserved': True, 'masked_seen': True}


def rank_chunk(args, chunk, spec, out, corpus, checkpoint, semantic, model, seen, rank, world, device):
    out.mkdir(parents=True, exist_ok=True)
    queries, _ = load_queries(chunk, spec, corpus)
    config = config_for_chunk(args, chunk, spec, corpus, checkpoint, semantic)
    if (out / 'COMPLETE').exists():
        tiger.require(tiger.read(out / 'run_config.json') == config, 'A completed ranking belongs to another cohort/model')
        audit_completed(out); return
    with (out / f'.rank{rank}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = out / 'run_config.json'
        if rank == 0:
            if config_path.exists(): tiger.require(tiger.read(config_path) == config, 'Frozen full-test rank configuration differs')
            else: tiger.atomic_json(config_path, config)
        deadline = time.monotonic() + args.peer_timeout
        while not config_path.exists():
            tiger.require(not STOP and time.monotonic() < deadline, 'Stopped/timeout waiting for full-test config')
            time.sleep(.2)
        tiger.require(tiger.read(config_path) == config, 'Ranks disagree about the fixed full-test experiment')
        assigned = queries[rank::world]
        for row in assigned:
            tiger.require(seen.get(str(row['user_id']), set()) <= set(row['history']),
                          'Full query history omits part of the strictly earlier fitted prefix')
        path = out / f'predictions.rank{rank}.jsonl'
        tiger.require(args.resume or not path.exists(), 'Existing rank journal requires explicit --resume')
        completed = journal_prefix(path, assigned, config, corpus, repair=args.resume)
        trie = tiger.SemanticTrie(semantic) if semantic else None
        with path.open('ab') as handle:
            def score(batch):
                if STOP: raise KeyboardInterrupt('Full-test ranking safely stopped')
                try:
                    if args.retriever == 'tiger':
                        tops = tiger.constrained_topk(model, [row['history'] for row in batch], [row['user_id'] for row in batch],
                            semantic, trie, k=args.k, beam_size=args.beam_size,
                            fit_seen=[seen.get(str(row['user_id']), set()) for row in batch], item_counts=corpus['counts'])
                    else:
                        tops = model.batch_topk([row['history'] for row in batch], args.k,
                            item_pool=corpus['pool'], item_counts=corpus['counts'])
                except torch.cuda.OutOfMemoryError:
                    tiger.require(len(batch) > 1, 'One full-test retrieval query cannot fit GPU')
                    torch.cuda.empty_cache(); middle = len(batch) // 2; score(batch[:middle]); score(batch[middle:]); return
                for row, top in zip(batch, tops):
                    record = {'index': row['index'], 'sample_id': row['sample_id'], 'domain': row['domain'], 'user_id': row['user_id'],
                        'candidate_item_ids': [corpus['vocab']['items'][item] for item in top['item_ids']],
                        'candidate_scores': top['scores'], 'checkpoint_sha256': checkpoint['files_sha256']['model.pt'],
                        'known_history_count': len(row['history']), 'history_count': len(row['history_item_ids']),
                        'ranking_source': top['ranking_source'], 'fitted_catalog_candidate_count': top['available_candidates']}
                    validate_prediction(record, row, config, corpus)
                    handle.write(json.dumps(record, allow_nan=False, separators=(',', ':')).encode() + b'\n')
                handle.flush(); os.fsync(handle.fileno())
            for start in range(completed, len(assigned), args.batch_size):
                score(assigned[start:start + args.batch_size])
                print(json.dumps({'rank': rank, 'chunk': chunk.name, 'completed': min(start + args.batch_size, len(assigned)),
                    'n_questions': len(assigned)}), flush=True)
        tiger.require(journal_prefix(path, assigned, config, corpus) == len(assigned), 'A full-test rank omitted queries')
        tiger.atomic_json(out / f'predictions.rank{rank}.COMPLETE.json', {'status': 'PASS',
            'config_sha256': tiger.digest(config_path), 'sha256': tiger.digest(path), 'n_questions': len(assigned)})
        if rank == 0:
            for peer in range(world):
                peer_marker = out / f'predictions.rank{peer}.COMPLETE.json'
                deadline = time.monotonic() + args.peer_timeout
                while not peer_marker.exists():
                    tiger.require(not STOP and time.monotonic() < deadline, 'Stopped/timeout waiting for ranking peer')
                    time.sleep(.2)
                marker = tiger.read(peer_marker); peer_path = out / f'predictions.rank{peer}.jsonl'
                tiger.require(marker['status'] == 'PASS' and marker['config_sha256'] == tiger.digest(config_path)
                    and marker['sha256'] == tiger.digest(peer_path)
                    and marker['n_questions'] == journal_prefix(peer_path, queries[peer::world], config, corpus)
                    == len(queries[peer::world]), 'Full-test peer shard differs')
            handles = [(out / f'predictions.rank{peer}.jsonl').open() for peer in range(world)]
            try:
                with (out / 'predictions.jsonl').open('w') as stream:
                    for index, query in enumerate(queries):
                        row = json.loads(handles[index % world].readline()); validate_prediction(row, query, config, corpus)
                        stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
            finally:
                for handle in handles: handle.close()
            manifest = {**config, 'schema': 'amazon_full_test_rank_v1', 'status': 'PASS',
                'predictions_sha256': tiger.digest(out / 'predictions.jsonl'),
                'retrieval_policy': 'unchanged frozen fit catalog/model; complete seen-history exclusion; latest200 encoded; empty-known-history fit-popularity fallback; no GT argument',
                'score_definition': 'joint semantic-ID+EOS log probability without child renormalization' if semantic else 'SASRec full-catalog item dot product'}
            tiger.atomic_json(out / 'ranking_manifest.json', manifest)
            files = ['run_config.json', 'ranking_manifest.json', 'predictions.jsonl']
            files += [name for peer in range(world) for name in (f'predictions.rank{peer}.jsonl', f'predictions.rank{peer}.COMPLETE.json')]
            tiger.atomic_json(out / 'COMPLETE', {'status': 'PASS', 'n_questions': len(queries),
                'config_sha256': tiger.digest(config_path), 'ranking_manifest_sha256': tiger.digest(out / 'ranking_manifest.json'),
                'files_sha256': {name: tiger.digest(out / name) for name in files}})


def rank(args):
    rank_id, world, local = [int(os.environ.get(key, default)) for key, default in (('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0'))]
    if args.prepare_only: rank_id, world = 0, args.world_size
    else: tiger.require(world == args.world_size and 0 <= rank_id < world, 'Wrong independent ranking topology')
    if args.cpu:
        tiger.require(args.smoke, 'CPU execution is restricted to explicit smoke fixtures'); torch.set_num_threads(2); device = torch.device('cpu')
    elif args.prepare_only: device = torch.device('cpu')
    else:
        tiger.require(args.devices == os.environ.get('CUDA_VISIBLE_DEVICES') == '3,6,7'
            and world == 3 and local == rank_id, 'Only physical GPUs 3,6,7 are authorized')
        torch.cuda.set_device(local); device = torch.device('cuda', local)
    corpus = tiger.load_corpus(args.fit_data)
    tiger.require(corpus['manifest']['domain'] == args.domain, 'Wrong original fitted corpus domain')
    checkpoint = verify_allowlist(args.checkpoint_allowlist, args.selection, args.retriever, args.domain, smoke=args.smoke)
    tiger.require(tiger.identity_equal(checkpoint['config']['data_identity'], corpus['identity'])
        and (args.smoke or not checkpoint['config'].get('smoke')), 'Weight does not bind the unchanged fit corpus')
    domain_manifest, chunks = full_chunks(args.test_data, corpus['identity'])
    if args.queries:
        selected = Path(args.queries).resolve()
        chunks = [(directory, spec) for directory, spec in chunks if selected == directory / 'queries_test.jsonl']
        tiger.require(len(chunks) == 1, 'Explicit query file is absent from the sealed full-test chunk index')
    semantic = tiger.load_semantics(args.semantic, corpus['identity']) if args.retriever == 'tiger' else None
    if semantic:
        tiger.require(tiger.identity_equal(checkpoint['config']['semantic_identity'], semantic['identity']), 'Frozen semantic addresses differ')
    if args.prepare_only:
        print(json.dumps({'status': 'PASS', 'n_chunks': len(chunks), 'n_questions': sum(spec['n_questions'] for _, spec in chunks),
                          'source_sha256': source_identity(), 'no_gpu_started': True})); return
    cls, cfg = (tiger.TIGER, tiger.TIGERConfig) if args.retriever == 'tiger' else (sas.SASRecV2, sas.SASRecV2Config)
    model = cls(cfg(**checkpoint['config']['model'])).to(device)
    model.load_state_dict(torch.load(Path(checkpoint['path']) / 'model.pt', map_location='cpu', weights_only=True), strict=True)
    model.eval(); seen = fit_seen(corpus['directory'])
    for directory, spec in chunks:
        target = Path(args.out).resolve() / 'chunks' / directory.name if args.all_chunks else Path(args.out).resolve()
        rank_chunk(args, directory, spec, target, corpus, checkpoint, semantic, model, seen, rank_id, world, device)
    if args.all_chunks and rank_id == 0:
        evidence = {}
        for directory, spec in chunks:
            path = Path(args.out).resolve() / 'chunks' / directory.name / 'COMPLETE'
            deadline = time.monotonic() + args.peer_timeout
            while not path.exists():
                tiger.require(not STOP and time.monotonic() < deadline, 'Stopped/timeout awaiting complete chunk'); time.sleep(.2)
            evidence[str(path)] = tiger.digest(path)
        tiger.atomic_json(Path(args.out) / 'COMPLETE', {'status': 'PASS', 'schema': 'amazon_full_test_domain_ranking_v1',
            'n_questions': domain_manifest['n_questions'], 'n_chunks': len(chunks), 'evidence_sha256': evidence})


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest='command', required=True)
    seal = sub.add_parser('seal-allowlist')
    seal.add_argument('--tiger-selection', required=True); seal.add_argument('--sasrec-selection', required=True)
    seal.add_argument('--out', required=True); seal.add_argument('--smoke', action='store_true')
    run = sub.add_parser('rank')
    for name in ('retriever', 'domain', 'fit-data', 'test-data', 'selection', 'checkpoint-allowlist', 'out'):
        run.add_argument('--' + name, required=True)
    run.add_argument('--semantic'); choice = run.add_mutually_exclusive_group(required=True)
    choice.add_argument('--queries'); choice.add_argument('--all-chunks', action='store_true')
    run.add_argument('--k', type=int, default=10); run.add_argument('--beam-size', type=int, default=64)
    run.add_argument('--batch-size', type=int, default=8); run.add_argument('--devices', default='3,6,7')
    run.add_argument('--world-size', type=int, default=3); run.add_argument('--peer-timeout', type=float, default=7200)
    for name in ('cpu', 'smoke', 'resume', 'prepare-only'): run.add_argument('--' + name, action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'rank':
        tiger.require(args.retriever in ('tiger', 'sasrec') and args.k > 0 and args.beam_size >= args.k
            and args.batch_size > 0 and args.peer_timeout > 0 and args.world_size > 0,
            'Invalid frozen full-test ranking recipe')
        tiger.require(args.retriever != 'tiger' or args.semantic, 'TIGER needs the original sealed semantic addresses')
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.command == 'seal-allowlist': seal_allowlist(args); return
    def stop(*_):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    rank(args)


if __name__ == '__main__': main()
