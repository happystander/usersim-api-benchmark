"""Current-host paths for the explicitly migrated three-GPU TIGER campaign."""
from __future__ import annotations

import os
from pathlib import Path

from amazon_rerank_campaign_common import atomic_json, digest, now, read, require, verify_files, verify_seal

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'archives/l20_return_20261015/root'
ORIGINAL = ARCHIVE / 'runs/amazon_tiger_decider_rerank_20261014'
PREVIOUS = ARCHIVE / 'runs/amazon_sasrec_decider_rerank_v2_20261013'
OUT = ROOT / 'runs/amazon_tiger_decider_rerank_migrated_20261015_socket'
DATA = ARCHIVE / 'data/processed/amazon_sasrec_rerank_v2_20261013'
SEMANTICS = ARCHIVE / 'data/processed/amazon_tiger_rerank_20261014'
MODEL = ARCHIVE / 'data/models/decider_2b_v8'
SFT = ARCHIVE / 'runs/decider_joint_sft210k_then_rl50k_20261007/sft/checkpoints/step_00004375'
RL = ARCHIVE / 'runs/decider_amazon_sasrec_rl50k_20261011/rl/checkpoints/step_00002084'
METADATA = ARCHIVE / 'data/processed/decider_amazon_sasrec_candidates_20261011/metadata_0core_valid_v1/metadata.sqlite3'
MIGRATION = ROOT / 'results/l20_return_migration_20261015/manifest.json'
PYTHON = ROOT / '.venv-decider/bin/python'
DOMAINS = ('amazon_industrial', 'amazon_games', 'amazon_office')
DEVICES = (3, 6, 7)
LOCKS = (ROOT / 'logs/runs/kev_gpu0_7.lock', ROOT / 'logs/runs/decider_gpu5_6.lock',
         ROOT / 'logs/runs/tiger_gpu3_6_7.lock')
COMMUNICATION_ENV = {'NCCL_IB_DISABLE': '1', 'NCCL_P2P_DISABLE': '1',
                     'NCCL_DEBUG': 'INFO', 'NCCL_DEBUG_SUBSYS': 'INIT,GRAPH,NET'}


def environment(*, cpu=False):
    return dict(os.environ, **COMMUNICATION_ENV, CUDA_VISIBLE_DEVICES='' if cpu else ','.join(map(str, DEVICES)),
                OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
                PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider'))


def status(state, stage, **extra):
    atomic_json(OUT / 'status.json', {'state': state, 'stage': stage, 'time': now(),
                'pid': os.getpid(), 'physical_devices': list(DEVICES), **extra})
