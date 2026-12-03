#!/usr/bin/env python3
"""Read-only CPU comparison of 2- versus 16-worker encoding of fixed rows."""
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import prepare_decider_movielens_stage2 as builder


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU-only invocation required")
    os.environ.update(TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    out = builder.ROOT / "data/processed/decider_movielens32m_enriched_balanced100k_10k_v1"
    with (out / "train.selection.jsonl").open() as f:
        all_rows = [json.loads(line) for line in f]
    rows = all_rows[:127] + [max(all_rows, key=lambda row: row["source_history_count"])]
    args = SimpleNamespace(out=out, tokenizer=builder.ROOT / "data/models/decider_2b_v8", max_length=10000, min_history=10, rich_history_budget=1500, workers=2)
    compared = {}
    for workers in (2, 16):
        args.workers = workers
        start = time.monotonic()
        fingerprints = []
        for batch in builder.encoded_batches(rows, args):
            for item, record, prompt in batch:
                fingerprints.append(hashlib.sha256(builder.dump([item, record, prompt]).encode()).hexdigest())
        compared[str(workers)] = {"seconds": time.monotonic() - start, "rows": len(fingerprints), "ordered_hash": hashlib.sha256(builder.dump(fingerprints).encode()).hexdigest()}
        print(json.dumps({"workers": workers, **compared[str(workers)]}), flush=True)
    assert compared["2"]["rows"] == compared["16"]["rows"] == 128
    assert compared["2"]["ordered_hash"] == compared["16"]["ordered_hash"]
    record = {"status": "PASS", "code_sha256": builder.sha(Path(builder.__file__)), "comparison": compared, "scope": "All native IDs, labels, slots, metadata, raw records and readable prompt text byte-equivalent in original selection order; includes longest 9177-event history"}
    builder.write_json(builder.ROOT / "results/decider_movielens_parallelism_check.json", record)
    with (out / "execution_history.jsonl").open("a") as f:
        f.write(json.dumps({"event": "parallelism_determinism_verified", **record}) + "\n")
    previous = json.loads((out / "execution_history.jsonl").read_text().splitlines()[0])
    for name, expected in previous["protected_before"].items():
        assert builder.sha(out / name) == expected, name
    print("PASS; protected source/selection files unchanged", flush=True)


if __name__ == "__main__":
    main()
