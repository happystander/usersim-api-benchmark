"""Small orchestration primitives for the new natural-candidate experiment."""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/amazon_sasrec_decider_rerank_v2_20261013'
DATA = ROOT / 'data/processed/amazon_sasrec_rerank_v2_20261013'
PREVIOUS = ROOT / 'runs/decider_amazon_sasrec_rl50k_20261011'
MODEL = ROOT / 'data/models/decider_2b_v8'
SFT = ROOT / 'runs/decider_joint_sft210k_then_rl50k_20261007/sft/checkpoints/step_00004375'
RL = PREVIOUS / 'rl/checkpoints/step_00002084'
PYTHON = ROOT / '.venv-decider/bin/python'
DOMAINS = ('amazon_industrial', 'amazon_games', 'amazon_office')
DEVICES = (6, 7)
LOCKS = (ROOT / 'logs/runs/kev_gpu0_7.lock', ROOT / 'logs/runs/decider_gpu5_6.lock')


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def verify_files(files):
    require(bool(files), 'Missing immutable artifact evidence')
    for name, expected in files.items():
        require(Path(name).is_file() and digest(name) == expected, 'Artifact changed or absent: ' + name)


def verify_seal(directory):
    directory = Path(directory).resolve()
    seal = read(directory / 'COMPLETE')
    require(seal.get('status') == 'PASS', 'Incomplete artifact: ' + str(directory))
    covered = False
    if seal.get('manifest_sha256'):
        require(digest(directory / 'manifest.json') == seal['manifest_sha256'], 'Manifest differs from its seal')
        covered = True
    if seal.get('files_sha256'):
        files = {}
        for name, expected in seal['files_sha256'].items():
            path = (directory / name).resolve()
            require(not Path(name).is_absolute() and path.is_relative_to(directory) and path != directory,
                    'Artifact seal escaped its directory')
            files[str(path)] = expected
        verify_files(files)
        covered = True
    if seal.get('evidence_sha256'):
        verify_files(seal['evidence_sha256'])
        covered = True
    require(covered, 'Completion has no content evidence')
    return seal


def environment():
    return dict(os.environ, CUDA_VISIBLE_DEVICES='6,7', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
                HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider'))


def status(state, stage, **extra):
    atomic_json(OUT / 'status.json', {'state': state, 'stage': stage, 'time': now(),
                                     'pid': os.getpid(), 'physical_devices': list(DEVICES), **extra})
