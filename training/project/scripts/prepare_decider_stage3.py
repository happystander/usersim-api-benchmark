#!/usr/bin/env python3
"""Select 20K balanced Stage3 questions from frozen Stage1/Stage2 TRAIN caches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor/decider")]

from decider_usersim.stage3_data import prepare_stage3, verify_stage3_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/decider_stage3_mixed20k_balanced_v1")
    parser.add_argument("--stage1", type=Path, default=ROOT / "data/processed/decider_kuaisar_balanced100k_mmlu10k_8k_v2_uniform")
    parser.add_argument("--stage2", type=Path, default=ROOT / "data/processed/decider_movielens32m_enriched_balanced100k_10k_v1")
    parser.add_argument("--kuai-validation", type=Path, default=ROOT / "data/processed/decider_validation_balanced_8k_v1")
    parser.add_argument("--seed", type=int, default=20261005)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        result = verify_stage3_dataset(args.out, full_hashes=True)
    else:
        result = prepare_stage3(args.out, args.stage1, args.stage2, args.kuai_validation,
                                seed=args.seed, progress=lambda event: print(json.dumps(event), flush=True))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
