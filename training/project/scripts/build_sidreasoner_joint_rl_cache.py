#!/usr/bin/env python3
"""Audit and index complete three-domain ABC+C RL data without copying tokens."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/decider')]
from decider_usersim.sidreasoner_joint_rl_data import (
    DEFAULT_OUT, DEFAULT_SEED, build_cache, check_data, default_layout,
)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default=str(DEFAULT_OUT))
    p.add_argument('--curriculum-root')
    p.add_argument('--extension-root')
    p.add_argument('--author-root')
    p.add_argument('--seed', type=int, default=DEFAULT_SEED)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--audit-only', action='store_true')
    p.add_argument('--full-hashes', action='store_true')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.audit_only:
        result = check_data(args.out, full_hashes=args.full_hashes)
    else:
        result = build_cache(args.out, layout=default_layout(curriculum_root=args.curriculum_root,
            extension_root=args.extension_root, author_root=args.author_root),
            seed=args.seed, resume=args.resume)
    print(json.dumps({'status': result['status'], 'out': str(Path(args.out).resolve()),
        'n_questions': result['n_questions'], 'n_epochs': result['n_epochs'],
        'total_training_presentations': result['total_training_presentations'],
        'domain_counts': result['domain_counts'], 'seed': result['seed'], 'gpu_started': False}), flush=True)


if __name__ == '__main__': main()
