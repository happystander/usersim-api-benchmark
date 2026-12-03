#!/usr/bin/env python3
"""Download and seal official UserMirrorer Qwen 3B weights; never imports CUDA.

The published checkpoint is F32 and omits its tokenizer. The tokenizer is fetched
separately from the exact official Qwen2.5-3B-Instruct base revision, without
overwriting the fine-tuned model config. No third-party mirror is used.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
SHARED = Path('/data3/lyq/usersim_baselines_20261022')
UPSTREAM_REPO = 'https://github.com/Joinn99/UserMirrorer.git'
UPSTREAM_COMMIT = 'b6e628cdc6e9a439265d5375cdc44bf5d8a29e80'
MODEL_REPO = 'Joinn/UserMirrorrer-Qwen-DPO'
MODEL_REVISION = 'a21392d446310fe976d0bf9e096beefa50befb4b'
TOKENIZER_REPO = 'Qwen/Qwen2.5-3B-Instruct'
TOKENIZER_REVISION = 'aa8e72537993ba99e69dfaafa59ed015b17504d1'
SCHEMA = 'usermirrorer_official_model_v1'
WEIGHTS = {
    'model-00001-of-00003.safetensors': (4982131536, 'bea39ddd5ba4ae89594803a78b50ea2c802eb4ed19429d20240a85de0295a659'),
    'model-00002-of-00003.safetensors': (4932949336, 'd5565c6066c94eeabcb066b00c50ebe806f993638229f4c08fff2aa213e5b497'),
    'model-00003-of-00003.safetensors': (2428723160, '62372dfd144b493c64411e697c393dd64939f9be9229819a9f06f4a7f8a9a7d2'),
}
TOKENIZER_FILES = ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt')
MODEL_FILES = ('config.json', 'generation_config.json', 'model.safetensors.index.json', *WEIGHTS)
EXPOSURE = {
    'label': 'pretrained-target-domain-exposed',
    'known_training_domains': ['MIND', 'KuaiRec2', 'MovieLens', 'Goodreads', 'MobileRec', 'Steam', 'LastFM',
                               'Amazon Fashion', 'Amazon Beauty', 'Amazon Grocery', 'Amazon Office'],
    'overlap_with_our_evaluation_domains': ['MIND', 'KuaiRec', 'Amazon Office reranking'],
    'strict_unseen_domain_evidence': False,
    'note': 'Public model comparison; source-domain and exact user/interaction overlaps require separate audit. No held-out labels are read by this adapter.',
    'model_license': 'CC-BY-NC-4.0', 'code_license': 'MIT',
    'evidence': ['https://arxiv.org/html/2508.18142v2', 'https://huggingface.co/' + MODEL_REPO],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with temp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    temp.replace(path)


def upstream_identity(upstream):
    upstream = Path(upstream).resolve()
    head = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
    require(head == UPSTREAM_COMMIT, 'Upstream UserMirrorer commit changed')
    dirty = subprocess.check_output(['git', '-C', str(upstream), 'status', '--porcelain', '--untracked-files=no'], text=True)
    require(not dirty.strip(), 'Tracked upstream files are modified')
    return {'repo_url': UPSTREAM_REPO, 'commit': head,
            'files_sha256': {p: digest(upstream / p) for p in
                             ('LICENSE', 'usermirrorer/generator/template.py',
                              'usermirrorer/generator/classifier.py', 'usermirrorer/run_eval.py')}}


def metadata():
    return {'schema': SCHEMA, 'repo_id': MODEL_REPO, 'revision': MODEL_REVISION,
            'tokenizer_repo_id': TOKENIZER_REPO, 'tokenizer_revision': TOKENIZER_REVISION,
            'expected_weight_bytes': sum(s for s, _ in WEIGHTS.values()),
            'official_weight_dtypes': ['F32'], 'inference_dtype': 'bfloat16',
            'exposure_audit': EXPOSURE}


def seal(out, upstream):
    out = Path(out).resolve(); source = upstream_identity(upstream)
    for name, (size, expected) in WEIGHTS.items():
        p = out / name
        require(p.is_file() and p.stat().st_size == size, 'Missing/incomplete weight: ' + name)
        require(digest(p) == expected, 'Official HF LFS weight checksum mismatch: ' + name)
    files = {name: digest(out / name) for name in MODEL_FILES}
    files.update({'tokenizer/' + name: digest(out / 'tokenizer' / name) for name in TOKENIZER_FILES})
    cfg = json.loads((out / 'config.json').read_text())
    require(cfg['model_type'] == 'qwen2' and cfg['num_hidden_layers'] == 36
            and cfg['hidden_size'] == 2048 and cfg['vocab_size'] == 151936,
            'Unexpected UserMirrorer Qwen checkpoint architecture')
    index = json.loads((out / 'model.safetensors.index.json').read_text())
    require(set(index['weight_map'].values()) == set(WEIGHTS), 'Unexpected weight shard map')
    result = {**metadata(), 'status': 'PASS', 'model_path': str(out), 'upstream': source,
              'files_sha256': files, 'sealed_at': time.time()}
    path = out / 'PREPARED.json'
    if path.exists():
        prior = json.loads(path.read_text())
        require({k: v for k, v in prior.items() if k != 'sealed_at'} ==
                {k: v for k, v in result.items() if k != 'sealed_at'}, 'Prepared model identity differs')
        return prior
    atomic_json(path, result)
    return result


def verify_model(out, full_hash=True):
    out = Path(out).resolve(); p = out / 'PREPARED.json'
    result = json.loads(p.read_text())
    require(result.get('schema') == SCHEMA and result.get('status') == 'PASS'
            and result.get('repo_id') == MODEL_REPO and result.get('revision') == MODEL_REVISION
            and result.get('tokenizer_revision') == TOKENIZER_REVISION
            and Path(result['model_path']).resolve() == out and result.get('exposure_audit') == EXPOSURE,
            'Untrusted prepared model identity')
    expected_files = set(MODEL_FILES) | {'tokenizer/' + x for x in TOKENIZER_FILES}
    require(set(result['files_sha256']) == expected_files, 'Model seal does not cover all required files')
    for name, expected in result['files_sha256'].items():
        file = out / name
        require(file.is_file(), 'Missing sealed model file: ' + name)
        if name in WEIGHTS:
            require(file.stat().st_size == WEIGHTS[name][0] and expected == WEIGHTS[name][1],
                    'Official weight metadata changed')
        if full_hash:
            require(digest(file) == expected, 'Changed sealed model file: ' + name)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('download', 'seal', 'verify', 'metadata'), default='download')
    p.add_argument('--out', type=Path, default=SHARED / 'models/UserMirrorer-Qwen-DPO')
    p.add_argument('--upstream', type=Path, default=ROOT / 'third_party/baselines/usermirrorer')
    p.add_argument('--max-workers', type=int, default=3)
    args = p.parse_args(argv)
    if args.mode == 'metadata':
        print(json.dumps(metadata(), ensure_ascii=False, indent=2)); return
    if args.mode == 'verify':
        print(json.dumps(verify_model(args.out), ensure_ascii=False, indent=2)); return
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == 'download':
            os.environ['HF_HOME'] = str(SHARED / 'cache/huggingface')
            from huggingface_hub import snapshot_download
            upstream_identity(args.upstream)
            atomic_json(args.out / 'DOWNLOAD_STARTED.json', {**metadata(), 'started_at': time.time()})
            snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir=str(args.out),
                              allow_patterns=[*MODEL_FILES, 'README.md'], max_workers=args.max_workers)
            snapshot_download(TOKENIZER_REPO, revision=TOKENIZER_REVISION, local_dir=str(args.out / 'tokenizer'),
                              allow_patterns=[*TOKENIZER_FILES, 'LICENSE'], max_workers=args.max_workers)
        result = seal(args.out, args.upstream)
        print(json.dumps({'status': 'PASS', 'model_path': str(args.out),
                          'model_manifest_sha256': digest(args.out / 'PREPARED.json'),
                          'repo_id': result['repo_id'], 'revision': result['revision']}, indent=2))


if __name__ == '__main__':
    main()
