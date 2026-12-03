"""Pin and verify official simulator checkpoints without loading CUDA."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil

from huggingface_hub import HfApi, snapshot_download

from metrics import atomic_json, digest, require


DEFAULT_BASE = Path('/data3/lyq/usersim_baselines_20261022')
SPECS = {
    'osim4b': {'repo_id': 'cmu-lti/osim-4b', 'directory': 'OSim-4B',
        'paper': 'https://arxiv.org/abs/2606.14199',
        'source_code': 'https://github.com/sunnweiwei/OdysSim',
        'task_scope': 'released human-simulation model; adapted to discrete feedback',
        'training_domain_exposure': 'public mixed behavioral pretraining; exact benchmark overlap unverified'},
    'mimesis4b': {'repo_id': 'phanviethoang1512/MIMESIS-4B', 'directory': 'MIMESIS-4B',
        'paper': 'https://arxiv.org/abs/2610.09484',
        'source_code': 'https://github.com/VietHoang1512/mimesis',
        'task_scope': 'released conversational user simulator; adapted to discrete feedback',
        'training_domain_exposure': 'OdysSim/ThoughtTrace/behavior tasks; exact benchmark overlap unverified'},
}


def prepare(key, base):
    spec = SPECS[key]
    directory = base / 'models' / spec['directory']
    directory.mkdir(parents=True, exist_ok=True)
    info = HfApi().model_info(spec['repo_id'], files_metadata=True)
    revision = info.sha
    require(isinstance(revision, str) and len(revision) == 40, 'Missing official revision')
    config_path = directory / 'baseline_model_request.json'
    request = {'schema': 'usersim_baseline_model_request_v1', 'key': key,
               **spec, 'revision': revision, 'local_dir': str(directory)}
    if config_path.exists():
        old = json.loads(config_path.read_text())
        require(old['repo_id'] == spec['repo_id'], 'Local model directory belongs to another model')
        # A resumed download retains the originally pinned revision.
        revision = old['revision']
        request['revision'] = revision
        info = HfApi().model_info(spec['repo_id'], revision=revision, files_metadata=True)
    else:
        atomic_json(config_path, request)
    wanted = [r for r in info.siblings if r.rfilename.endswith(('.json', '.safetensors', '.model', '.tiktoken', '.jinja'))
              or r.rfilename in ('README.md', 'LICENSE', 'LICENSE.txt', 'merges.txt', 'vocab.txt')]
    requested_bytes = sum(r.size or 0 for r in wanted)
    free = shutil.disk_usage(base).free
    require(free > max(40 << 30, requested_bytes + (10 << 30)), 'Insufficient data3 space for model preparation')
    snapshot_download(spec['repo_id'], revision=revision, local_dir=directory,
        cache_dir=base / 'cache/huggingface/hub',
        allow_patterns=[r.rfilename for r in wanted], max_workers=3)
    entries = {}
    for remote in wanted:
        path = directory / remote.rfilename
        require(path.is_file(), f'Missing official model file: {remote.rfilename}')
        actual = digest(path)
        lfs = getattr(remote, 'lfs', None)
        expected = getattr(lfs, 'sha256', None) if lfs else None
        if isinstance(lfs, dict):
            expected = lfs.get('sha256')
        if expected:
            require(actual == expected, f'Official model LFS hash mismatch: {remote.rfilename}')
        entries[remote.rfilename] = {'bytes': path.stat().st_size, 'sha256': actual,
                                    'official_lfs_sha256': expected}
    require(any(n.endswith('.safetensors') for n in entries), 'No actual checkpoint weights')
    require('config.json' in entries and 'tokenizer.json' in entries, 'Missing model configuration or tokenizer')
    cfg = json.loads((directory / 'config.json').read_text())
    manifest = {**request, 'status': 'PASS', 'prepared_at': datetime.now().astimezone().isoformat(),
        'files': entries, 'model_type': cfg.get('model_type'), 'architectures': cfg.get('architectures'),
        'files_sha256': {name: value['sha256'] for name, value in entries.items()},
        'exposure_audit': {'label': spec['training_domain_exposure'],
                           'strict_unseen_domain_evidence': False,
                           'source': 'public model card; exact pretraining overlap is not verified'},
        'trust_remote_code': False, 'cuda_loaded': False,
        'code_adaptation': 'No original simulator training claimed; external pretrained inference comparison.'}
    atomic_json(directory / 'baseline_model_manifest.json', manifest)
    print(json.dumps({'key': key, 'status': 'PASS', 'path': str(directory),
                      'revision': revision, 'bytes': sum(x['bytes'] for x in entries.values()),
                      'model_type': cfg.get('model_type')}, ensure_ascii=False), flush=True)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models', choices=tuple(SPECS), nargs='+', default=list(SPECS))
    ap.add_argument('--base', type=Path, default=DEFAULT_BASE)
    args = ap.parse_args()
    args.base.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('HF_HOME', str(args.base / 'cache/huggingface'))
    os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda k: prepare(k, args.base), args.models))


if __name__ == '__main__':
    main()
