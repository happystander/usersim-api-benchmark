#!/usr/bin/env python3
"""Score the original WMG training candidates with the frozen SFT4375 Decider."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
from itertools import islice
import json
import os
from pathlib import Path
import sys
import time


DEFAULT_PROJECT = Path('/data2/lyq/laya_usersim/laya_usersim')
DEFAULT_WMG = Path('/data3/lyq/wmg_rl_decider_20261027')
ADAPTER_RELATIVE = Path('runs/decider_joint_sft210k_then_rl50k_20261007/sft/checkpoints/step_00004375')
ADAPTER_SHA = '74e66777775fc1b3c811a7564dc46b6481170b6c3075392576d78d5e473051be'
LOCK_SHA = '33b453196eed17986681c5112e20d3cf42e7494307505fcc8e21067c5ff79678'
RATING_SHA = 'cd048950aa9e78a776d471177b0ae52548fa93e2597fdb92e2b2a7d37f32bff6'
CORE_SHA = '56a5322522cdb1cb703f1391c23a2b157ced7b6a7463d1d2258c3ba0e716928f'
PROJECT_SOURCE_SHA = {
    'scripts/baselines/native_decider_adapter_v3.py': 'ba2a56ae1478f2f27287ccf1524d59fcfd1fc15dedfd5571b75cad6ff084ce09',
    'scripts/evaluate_decider_benchmarks.py': '8bdf8f1a465618755a1d541744b3d13ba587197ef9ea0886238217b6a3fb1615',
    'src/decider_usersim/runtime.py': '5b5b5fa7569e6234401e2d0f653911336353c40e7ada3e10291c23c64a6b9b19',
    'vendor/decider/decider/model.py': '2feae466895e84b7637ee3504522d809d88dded0b290f6c87b071e4b7f43e027',
    'vendor/decider/decider/prompt.py': '46f8158cd00c708408f6340340517c5a0c50fb0a339d0e46cd0a30f8801624cd',
}
SCHEMA = 'wmg_frozen_sft4375_rating_shard_v1'
EXPECTED_ROWS = 192_076


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def checked_sha(path, expected):
    require(sha(path) == expected, f'Pinned content changed: {path}')
    return expected


def load_core(wmg, project):
    path = wmg / 'src/score_decider_rewards.py'
    checked_sha(path, CORE_SHA)
    spec = importlib.util.spec_from_file_location('_validated_wmg_decider_core', path)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    core.ROOT, core.NEW = project, wmg
    sys.path[:0] = [str(project / 'scripts'), str(project / 'src'), str(project / 'vendor/decider')]
    return core


def install_input_guard(project, wmg, input_files):
    roots = (project / 'data/raw', project / 'data/processed', wmg / 'data')
    allowed = {path.resolve() for path in input_files}

    def guard(event, args):
        if event != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        labels = path.name in ('golds.bin', 'gold.bin') or path.name.startswith('labels.')
        if labels or (any(path.is_relative_to(root) for root in roots) and path not in allowed):
            raise PermissionError(f'Reward worker cannot read target labels or unregistered inputs: {path}')

    sys.addaudithook(guard)


def validate_model(adapter, model_directory, lock, engine):
    checked_sha(lock, LOCK_SHA)
    for name, pin in engine.SFT_FILES.items():
        checked_sha(adapter / name, pin)
    base, identity = engine.common.model_identity(model_directory, adapter, lock)
    progress = identity['progress']
    require(progress['update'] == 4375 and progress['epoch'] == 1 and progress['epoch_endpoint'] is True,
            'SFT4375 epoch endpoint required')
    require(identity['files_sha256']['adapter_model.safetensors'] == ADAPTER_SHA, 'SFT4375 weights differ')
    return base, identity


def assigned_rows(source, shard_index, n_shards, limit=0):
    with source.open() as handle:
        lines = islice(handle, shard_index, None, n_shards)
        for line in islice(lines, limit or None):
            row = json.loads(line)
            require(row['schema'] == 'wmg_candidate_rating_input_v1' and row['split'] == 'train',
                    'Only preregistered training candidates may be scored')
            require(type(row['candidate_index']) is int and row['candidate_index'] in range(4) and
                    row['reward_uid'] == f"{row['row_uid']}::candidate_{row['candidate_index']}",
                    'Candidate index or identity differs')
            yield row


@contextmanager
def output_lock(path):
    path.mkdir(parents=True, exist_ok=True)
    with (path / 'run.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def repair_interrupted_tail(journal):
    if not journal.exists():
        return
    with journal.open('rb+') as handle:
        handle.seek(0, os.SEEK_END)
        while handle.tell() > 0:
            end = handle.tell()
            start = max(0, end - 8192)
            handle.seek(start)
            block = handle.read(end - start)
            newline = block.rfind(b'\n')
            if newline >= 0:
                handle.truncate(start + newline + 1)
                return
            handle.seek(start)
        handle.truncate(0)


def run_scoring(args, source, core, engine, config):
    import torch
    from transformers import AutoTokenizer

    out = args.out.resolve()
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            'Make exactly one assigned CUDA device visible')
    config_sha = core.digest(config)
    with output_lock(out):
        manifest = out / 'run_config.json'
        journal = out / 'rewards.jsonl'
        complete = out / 'COMPLETE.json'
        if manifest.exists():
            require(args.resume and read(manifest) == config, 'Existing output requires --resume and identical config')
        else:
            require(not journal.exists() and not complete.exists(), 'Unbound output files already exist')
            core.atomic(manifest, config)
        if complete.exists():
            previous = read(complete)
            require(previous['status'] == 'PASS' and previous['config_sha256'] == config_sha,
                    'Mismatched existing completion receipt')
            for name, pin in previous['files_sha256'].items():
                checked_sha(out / name, pin)
            print(json.dumps(previous), flush=True)
            return

        repair_interrupted_tail(journal)
        tokenizer = AutoTokenizer.from_pretrained(config['base']['path'], local_files_only=True)
        rows = assigned_rows(source, args.shard_index, args.n_shards, args.limit)
        done = 0
        if journal.exists():
            with journal.open() as recovered:
                for line in recovered:
                    row = next(rows, None)
                    require(row is not None, 'Reward journal contains extra rows')
                    _, meta = core.encode(row, tokenizer, 10_000)
                    record = json.loads(line)
                    require(record['teacher_adapter_sha256'] == ADAPTER_SHA, 'Recovered teacher identity changed')
                    core.check_record(record, meta, config_sha)
                    done += 1
        model = None
        started = time.monotonic()
        with journal.open('a') as handle:
            while chunk := [core.encode(row, tokenizer, 10_000) for row in islice(rows, 96)]:
                if model is None:
                    model, loading = engine.common.load_model(config['base']['path'], config['adapter']['path'])
                    require(loading['adapter_tensors_exactly_verified'] == 372, 'Frozen SFT adapter loading incomplete')
                    model.to('cuda:0')
                    core.atomic(out / 'loading_info.json', loading)
                lengths = [len(item['ids']) for item, _ in chunk]

                def score(indices):
                    batch = engine.native_batch([chunk[i][0] for i in indices], tokenizer.pad_token_id, 'cuda:0')
                    with torch.inference_mode():
                        logits = model.slot_logits(**batch).float()[:, :5]
                        probabilities = logits.softmax(-1)
                        expectation = (probabilities * torch.arange(1, 6, device=probabilities.device)).sum(-1)
                    records = []
                    for i, z, p, expected in zip(indices, logits.cpu(), probabilities.cpu(), expectation.cpu(), strict=True):
                        meta = chunk[i][1]
                        value = dict(meta, config_sha256=config_sha, teacher_adapter_sha256=ADAPTER_SHA,
                                     logits=z.tolist(), probabilities=p.tolist(), reward_argmax_rating=int(z.argmax()) + 1,
                                     expected_rating=float(expected))
                        value['record_sha256'] = core.digest(value)
                        core.check_record(value, meta, config_sha)
                        records.append(value)
                    return records

                for indices in engine.microbatches(range(len(chunk)), lengths, args.batch_rows, args.batch_tokens):
                    records = engine.common.split_on_oom(indices, score, lambda n: print(f'OOM split after {n} rows', flush=True))
                    for record in records:
                        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                    done += len(records)
                handle.flush()
                os.fsync(handle.fileno())
                if done % (96 * 10) == 0:
                    print(json.dumps({'n_completed': done, 'elapsed_seconds': time.monotonic() - started}), flush=True)
        expected = len(range(args.shard_index, EXPECTED_ROWS, args.n_shards))
        if args.limit:
            expected = min(expected, args.limit)
        require(done == expected, f'Incomplete shard: {done}/{expected}')
        checked_sha(source, RATING_SHA)
        files = {name: sha(out / name) for name in ('run_config.json', 'loading_info.json', 'rewards.jsonl')}
        result = {'status': 'PASS', 'schema': SCHEMA, 'n_rows': done, 'real_target_labels_read': False,
                  'production_result_eligible': not args.limit, 'config_sha256': config_sha, 'files_sha256': files}
        core.atomic(complete, result)
        print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=DEFAULT_PROJECT)
    parser.add_argument('--wmg-root', type=Path, default=DEFAULT_WMG)
    parser.add_argument('--base', type=Path)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--n-shards', type=int, default=1)
    parser.add_argument('--batch-rows', type=int, default=12)
    parser.add_argument('--batch-tokens', type=int, default=32768)
    parser.add_argument('--limit', type=int, default=0, help='Diagnostic only. Outputs cannot enter the training cache.')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    require(0 <= args.shard_index < args.n_shards <= EXPECTED_ROWS, 'Invalid shard count/index')
    require(args.limit >= 0 and args.batch_rows > 0 and args.batch_tokens >= 10000, 'Invalid inference budget')
    require(args.verify_only or args.out is not None, '--out is required for scoring')
    wmg, project = args.wmg_root.resolve(), args.project.resolve()
    source = (wmg / 'data/train/rating_reward_inputs.jsonl').resolve()
    if args.out is not None:
        require(not any(args.out.resolve().is_relative_to(root) for root in (wmg / 'data', project / 'data')),
                'Reward output must stay separate from source datasets')
    install_input_guard(project, wmg, [source])
    checked_sha(source, RATING_SHA)
    core = load_core(wmg, project)
    sources = {name: checked_sha(project / name, pin) for name, pin in PROJECT_SOURCE_SHA.items()}
    engine = core.load_engine()
    base, adapter = validate_model(args.adapter or project / ADAPTER_RELATIVE,
                                   args.base or project / 'data/models/decider_2b_v8',
                                   project / 'configs/decider_model_lock.json', engine)
    config = {'schema': SCHEMA, 'source_sha256': RATING_SHA, 'base': base, 'adapter': adapter,
              'core_sha256': CORE_SHA, 'script_sha256': sha(Path(__file__).resolve()), 'project_source_sha256': sources,
              'shard_index': args.shard_index, 'n_shards': args.n_shards, 'limit': args.limit,
              'batch_rows': args.batch_rows, 'batch_tokens': args.batch_tokens, 'temperature': 1.0}
    if args.verify_only:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(base['path'], local_files_only=True)
        sample = [core.encode(row, tokenizer, 10_000)[1] for row in islice(assigned_rows(source, 0, 1), 4)]
        require(len(sample) == 4 and [r['candidate_index'] for r in sample] == list(range(4)) and
                len({r['row_uid'] for r in sample}) == 1, 'Canonical candidate sample is incomplete')
        print(json.dumps({'status': 'PASS', 'smoke_candidate_count': len(sample),
                          'smoke_n_tokens': [item['n_tokens'] for item in sample],
                          'config_sha256': core.digest(config)}, indent=2))
        return
    run_scoring(args, source, core, engine, config)


if __name__ == '__main__':
    main()
