"""Paths and process environment for the author-split TIGER/Decider experiment."""
from pathlib import Path
import os

from amazon_rerank_campaign_common import atomic_json, digest, now, read, require, verify_files, verify_seal

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'archives/l20_return_20261015/root'
AUTHOR = ROOT / 'data/processed/sidreasoner_official_20261015/Amazon'
DATA = ROOT / 'data/processed/sidreasoner_tiger_20261015'
OUT = ROOT / 'runs/sidreasoner_tiger_decider_20261015'
MODEL = ARCHIVE / 'data/models/decider_2b_v8'
MODEL_LOCK = ARCHIVE / 'configs/decider_model_lock.json'
SFT = ARCHIVE / 'runs/decider_joint_sft210k_then_rl50k_20261007/sft/checkpoints/step_00004375'
RL = ARCHIVE / 'runs/decider_amazon_sasrec_rl50k_20261011/rl/checkpoints/step_00002084'
PYTHON = ROOT / '.venv-decider/bin/python'
DEVICES = (3, 6, 7)
DOMAINS = ('amazon_industrial', 'amazon_games', 'amazon_office')
CATEGORIES = dict(zip(DOMAINS, ('Industrial_and_Scientific', 'Video_Games', 'Office_Products')))
AUTHOR_COMMIT = '2575927501d3412100c02cd8921867ec1f60a4d4'
PAPER = 'https://arxiv.org/html/2603.23183v2'
REPOSITORY = 'https://github.com/HappyPointer/SIDReasoner'


def environment(devices=DEVICES):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(map(str, devices)),
        PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2',
        MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        NCCL_IB_DISABLE='1', NCCL_P2P_DISABLE='1',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
        PYTHONPATH=str(ROOT / 'src') + ':' + str(ROOT / 'vendor/decider'))


def status(state, stage, **extra):
    atomic_json(OUT / 'status.json', {'state': state, 'stage': stage,
        'time': now(), 'pid': os.getpid(), 'physical_devices': list(DEVICES), **extra})
