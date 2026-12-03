"""Shared paths for the separately queued TIGER natural-candidate experiment."""
from __future__ import annotations

from pathlib import Path
import os

from amazon_rerank_campaign_common import (
    ROOT, DATA, MODEL, SFT, RL, PYTHON, DOMAINS, DEVICES, LOCKS,
    atomic_json, digest, now, read, require, verify_files, verify_seal,
    environment as _environment,
)

OUT = ROOT / 'runs/amazon_tiger_decider_rerank_20261014'
PREVIOUS = ROOT / 'runs/amazon_sasrec_decider_rerank_v2_20261013'
SEMANTICS = ROOT / 'data/processed/amazon_tiger_rerank_20261014'
EMBED_MODEL = ROOT / 'data/models/sentence_t5_base'
METADATA = ROOT / 'data/processed/decider_amazon_sasrec_candidates_20261011/metadata_0core_valid_v1/metadata.sqlite3'


def environment():
    return _environment()


def status(state, stage, **extra):
    atomic_json(OUT / 'status.json', {'state': state, 'stage': stage, 'time': now(),
                'pid': os.getpid(), 'physical_devices': list(DEVICES), **extra})


def owned_controller(pid):
    proc = Path('/proc') / str(pid)
    if not proc.exists():
        return False
    require(proc.stat().st_uid == os.getuid(), 'Controller PID belongs to another user')
    argv = [arg.decode() for arg in (proc / 'cmdline').read_bytes().split(b'\0') if arg]
    require(str(ROOT / 'scripts/run_amazon_tiger_decider_rerank.py') in argv,
            'Recorded controller PID was reused')
    require((proc / 'cwd').resolve() == ROOT.resolve(), 'Controller changed working directory')
    return True
