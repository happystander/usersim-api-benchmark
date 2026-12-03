#!/usr/bin/env python3
"""Freeze native Decider 8K question rows from the audited mixed request data."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor/decider")]
from decider_usersim.data import iter_requests, sha256_file, write_tokenized_split


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/processed/kev_kuaisar_balanced100k_mmlu10k_v1")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "data/models/decider_2b_v8")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/decider_kuaisar_balanced100k_mmlu10k_8k_v1")
    parser.add_argument("--max-length", type=int, default=8192, choices=[8192])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--tokenizer-workers", type=int, default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Choose a new cache directory; existing artifacts are immutable")
    if args.batch_size < 1 or args.tokenizer_workers < 1:
        parser.error("Batch size and tokenizer workers must be positive")
    if not (args.source / "COMPLETE").exists():
        raise ValueError("Mixed source dataset is incomplete")
    source_hash = sha256_file(args.source / "manifest.json")
    completed = json.loads((args.source / "COMPLETE").read_text())
    if source_hash != completed["manifest_sha256"]:
        raise ValueError("Source manifest changed after completion")
    source = json.loads((args.source / "manifest.json").read_text())
    for split in ("train", "validation"):
        if sha256_file(args.source / f"{split}.jsonl") != source["splits"][split]["sha256"]:
            raise ValueError(f"Changed source split: {split}")
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = str(args.tokenizer_workers)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer must define the model's actual padding token")
    config = json.loads((args.tokenizer / "decider_config.json").read_text())
    from decider.prompt import resolve_layout
    if resolve_layout(config) != "plain":
        raise ValueError("This cache is specifically for the released plain-layout checkpoint")
    args.out.mkdir(parents=True)
    write_json(args.out / "PREPARING.json", {"started_at": datetime.now(timezone.utc).isoformat(),
               "source": str(args.source.resolve()), "tokenizer": str(args.tokenizer.resolve())})
    started = time.monotonic()
    last = [0.0]
    def progress(info):
        now = time.monotonic()
        if now - last[0] >= 20:
            print(json.dumps({"event": "tokenizing", **info, "elapsed_s": round(now - started, 2)}), flush=True)
            last[0] = now
    splits = {}
    for split in ("train", "validation"):
        expected = source["splits"][split]
        info = write_tokenized_split(iter_requests(args.source / f"{split}.jsonl"), args.out, split, tokenizer,
                    max_length=args.max_length, batch_size=args.batch_size, single_question=split == "train",
                    expected_records=expected["n_records"], expected_questions=expected["n_questions"], progress=progress)
        for key, labels in expected["labels"].items():
            actual = info["labels"][key]
            count = actual["class_counts"] + [0] * (len(labels["class_counts"]) - len(actual["class_counts"]))
            if actual["valid"] != labels["valid"] or count != labels["class_counts"]:
                raise ValueError(f"Question conversion changed class counts: {split}/{key}")
            actual["class_counts"] = count
        info["source_sha256"] = expected["sha256"]
        splits[split] = info
        print(json.dumps({"event": "split_complete", "split": split, "n_questions": info["n_questions"],
                          "sequence_length": info["sequence_length"], "context": info["context"]}), flush=True)
    tokenizer_files = {path.name: sha256_file(path) for path in sorted(args.tokenizer.iterdir())
                       if path.is_file() and ("token" in path.name or path.name in ("vocab.json", "merges.txt", "decider_config.json"))}
    upstream = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "vendor/decider", text=True).strip()
    manifest = {"dataset": "Decider native KuaiSAR balanced questions + MMLU auxiliary_train",
                "version": args.out.name, "created_at": datetime.now(timezone.utc).isoformat(),
                "source_directory": str(args.source.resolve()), "source_manifest_sha256": source_hash,
                "tokenizer_directory": str(args.tokenizer.resolve()), "tokenizer_class": type(tokenizer).__name__,
                "tokenizer_files_sha256": tokenizer_files, "pad_token_id": tokenizer.pad_token_id,
                "decider_repository_head": upstream, "max_length": args.max_length,
                "layout": "plain", "prompt_order": "state_first", "isolated": False,
                "option_order": "canonical; no shuffle or subsampling", "augmentation": "none",
                "truncation": "Complete native question/options first; only original context token tail is truncated. MMLU is never truncated.",
                "context_order": "Original candidate and most-recent-first history preserved; oldest history is at the truncated tail.",
                "record_unit": "one independently scored question and one answer slot per cache row",
                "action_keys": source["action_keys"], "source_question_ids": source["source_question_ids"],
                "splits": splits, "token_dtype": "little-endian uint32", "token_offset_unit": "tokens",
                "metadata_offset_unit": "bytes", "elapsed_seconds": round(time.monotonic() - started, 3),
                "code_sha256": {str(path.relative_to(ROOT)): sha256_file(path) for path in
                    (Path(__file__), ROOT / "src/decider_usersim/data.py", ROOT / "vendor/decider/decider/prompt.py",
                     ROOT / "vendor/decider/decider/systemone.py")}}
    write_json(args.out / "manifest.json", manifest)
    write_json(args.out / "COMPLETE", {"finished_at": datetime.now(timezone.utc).isoformat(),
                                       "manifest_sha256": sha256_file(args.out / "manifest.json")})
    (args.out / "PREPARING.json").unlink()
    print(json.dumps({"event": "complete", "out": str(args.out),
                      "splits": {key: value["n_questions"] for key, value in splits.items()},
                      "elapsed_seconds": manifest["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
