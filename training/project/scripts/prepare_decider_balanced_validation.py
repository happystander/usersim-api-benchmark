#!/usr/bin/env python3
"""Freeze class-balanced validation questions from the held-out validation pool.

Selection is independent of model predictions. Training/calibration/test target
events are never eligible; training user exposure counts define activity strata.
Existing datasets, running processes, and trainer sources are not modified.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "vendor/decider")]
from kev_usersim.balancing import stratified_select, uniform_quotas
from kev_usersim.data import KuaiSARSource, iter_jsonl, sha256_file
from prepare_kuaisar_kev_balanced import export_requests, filter_request, user_summary

EXCLUDED = {"search", "search_item_related"}
ACTIVITY_EDGES = [5, 10, 20, 50, 100, 200, 500]
PROTOCOL_KEYS = ("tokenizer_directory", "tokenizer_class", "tokenizer_files_sha256",
                 "pad_token_id", "decider_repository_head", "max_length", "layout",
                 "prompt_order", "isolated", "option_order", "augmentation", "truncation",
                 "context_order", "record_unit", "token_dtype", "token_offset_unit",
                 "metadata_offset_unit")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")


def activity_strata(training_users, validation_users):
    """Map each validation user to an activity bin computed from train only."""
    train_users, counts = np.unique(training_users, return_counts=True)
    positions = np.searchsorted(train_users, validation_users)
    exposure_counts = np.zeros(len(validation_users), dtype=np.int64)
    in_range = positions < len(train_users)
    matched = np.zeros(len(validation_users), dtype=bool)
    matched[in_range] = train_users[positions[in_range]] == validation_users[in_range]
    exposure_counts[matched] = counts[positions[matched]]
    return np.searchsorted(ACTIVITY_EDGES, exposure_counts, side="right"), exposure_counts


def select_action(column, events, strata, nclasses, total, seed):
    """Uniform class quotas, proportional activity strata, unique original rows."""
    valid = column >= 0
    if np.any(column[valid] >= nclasses):
        raise ValueError("Source label exceeds canonical option count")
    capacities = np.bincount(column[valid], minlength=nclasses)
    quotas = uniform_quotas(capacities, total)
    parts, audits = [], []
    for label, quota in enumerate(quotas):
        pool = np.flatnonzero(column == label)
        selected, audit = stratified_select(pool, strata[pool], events[pool], int(quota), seed=seed + label)
        if not np.all(column[selected] == label):
            raise ValueError("Selected label changed")
        parts.append(selected)
        audits.append({"label": label, **audit})
    selected = np.sort(np.concatenate(parts))
    if len(selected) != total or len(np.unique(selected)) != total:
        raise ValueError("Duplicated or missing selected question")
    return selected, {"pool_class_counts": capacities.tolist(),
                      "missing_in_pool": int((~valid).sum()),
                      "selected_class_counts": quotas.tolist(), "classes": audits}


def audit_request(request, targets, arrays, source_manifest):
    """Check persisted source identity, labels, user, and frozen history bounds."""
    meta = request["_meta"]
    if meta["split"] != "validation" or meta["source"] != "KuaiSAR/validation":
        raise ValueError("A non-validation target entered validation")
    event, begin, end = map(int, targets[meta["example_index"]])
    expected = {"event_id": event, "history_start_event": begin,
                "history_end_event_exclusive": end, "history_count": end - begin,
                "user_id": int(arrays["user_id"][event]),
                "target_time_ms": int(arrays["time_ms"][event])}
    if any(meta[key] != value for key, value in expected.items()):
        raise ValueError("Source identity or history bounds changed")
    state_hash = hashlib.sha256(" ".join(request["state"].casefold().split()).encode()).hexdigest()
    if meta["text_sha256"] != state_hash:
        raise ValueError("Original source state text changed")
    cutoff = source_manifest["splits"]["validation"]["history_cutoff_exclusive"]
    if not (0 <= begin <= end <= len(arrays["time_ms"])):
        raise ValueError("Invalid persisted history bounds")
    if (np.any(arrays["user_id"][begin:end] != arrays["user_id"][event])
            or np.any(arrays["time_ms"][begin:end] >= arrays["time_ms"][event])
            or np.any(arrays["date"][begin:end] >= cutoff)):
        raise ValueError("History crosses user, target time, or validation cutoff")
    for key, question in request["questions"].items():
        if key in EXCLUDED:
            raise ValueError("Excluded target question")
        qid = source_manifest["action_keys"].index(key)
        if meta["question_ids"][key] != qid or int(question["label"]) != int(arrays["labels"][event, qid]):
            raise ValueError("Canonical question ID or original gold label changed")


def prepare_raw(args):
    source_manifest = json.loads((args.source / "manifest.json").read_text())
    schema = json.loads((args.source / "schema.json").read_text())
    questions = json.loads((args.source / "questions.json").read_text())
    keys = [key for key in source_manifest["action_keys"] if key not in EXCLUDED]
    questions = {key: questions[key] for key in keys}
    targets = {split: np.load(args.source / f"{split}_targets.npy", mmap_mode="r")
               for split in ("train", "validation", "calibration", "test")}
    target_hashes = {}
    for split in targets:
        target_hashes[split] = sha256_file(args.source / f"{split}_targets.npy")
        if target_hashes[split] != source_manifest["splits"][split]["targets_sha256"]:
            raise ValueError(f"Source {split} target file changed")
    validation_targets = targets["validation"]
    events = np.asarray(validation_targets[:, 0])
    if len(np.unique(events)) != len(events):
        raise ValueError("Source validation target events are duplicated")
    arrays = {key: np.load(args.source / f"{key}.npy", mmap_mode="r")
              for key in ("labels", "user_id", "time_ms", "date")}
    labels, users = arrays["labels"][events], arrays["user_id"][events]
    strata, exposure_counts = activity_strata(arrays["user_id"][targets["train"][:, 0]], users)
    # Validation currently spans one date; assert it instead of silently dropping a date stratum.
    dates = np.unique(arrays["date"][events])
    if len(dates) != 1:
        raise ValueError("This protocol expects the original single-day validation pool")
    selected_by_event, selections = defaultdict(list), {}
    for key in keys:
        qid = source_manifest["action_keys"].index(key)
        binary = key in schema["binary"]
        nclasses = 2 if binary else len(questions[key]["criteria"])
        total = args.binary_per_action if binary else args.ordinal_per_action
        selected, audit = select_action(labels[:, qid], events, strata, nclasses, total,
                                         seed=args.seed + 97 * qid)
        expected_pool = source_manifest["splits"]["validation"]["labels"][key]["class_counts"]
        if audit["pool_class_counts"] != expected_pool:
            raise ValueError(f"Source manifest class counts changed: {key}")
        selections[key] = {**audit, "selected_users": user_summary(users[selected])}
        for index in selected:
            selected_by_event[int(index)].append(key)
        selections[key]["indices"] = selected
        print(json.dumps({"event": "selected_action", "action": key,
                          "pool_class_counts": audit["pool_class_counts"],
                          "selected_class_counts": audit["selected_class_counts"]}), flush=True)
    chosen_events = events[np.asarray(sorted(selected_by_event), dtype=np.int64)]
    overlap = {}
    for split in ("train", "calibration", "test"):
        overlap[split] = int(np.isin(chosen_events, targets[split][:, 0]).sum())
        if overlap[split]:
            raise ValueError(f"Validation target overlaps complete source {split} targets")
    args.raw_out.mkdir(parents=True)
    write_json(args.raw_out / "PREPARING.json", {"created_at": datetime.now(timezone.utc).isoformat()})
    (args.raw_out / "selection").mkdir()
    for key, audit in selections.items():
        selected = audit.pop("indices")
        np.save(args.raw_out / "selection" / f"{key}_indices.npy", selected)
        np.save(args.raw_out / "selection" / f"{key}_event_ids.npy", events[selected])
        audit["indices_sha256"] = sha256_file(args.raw_out / "selection" / f"{key}_indices.npy")
        audit["event_ids_sha256"] = sha256_file(args.raw_out / "selection" / f"{key}_event_ids.npy")
    selection = {"source_split": "validation", "source_pool_exposures": len(events), "seed": args.seed,
                 "selection_uses_model_predictions": False, "selection_uses_rng": False,
                 "without_replacement_within_action": True,
                 "class_policy": "Equal class counts independently within every action",
                 "activity_definition": "Number of exposures in the COMPLETE temporal train target pool, computed per user; unseen users have count zero",
                 "activity_edges": ACTIVITY_EDGES, "validation_dates": dates.tolist(),
                 "method": "Per class Hamilton activity-stratum quotas; midpoint samples in stable SplitMix64 event-ID order",
                 "validation_users_without_training_targets": int(np.unique(users[exposure_counts == 0]).size),
                 "actions": selections}
    write_json(args.raw_out / "selection.json", selection)
    print(json.dumps({"event": "loading_source_history", "selected_exposures": len(selected_by_event)}), flush=True)
    source = KuaiSARSource(args.source)
    def rows():
        for index in sorted(selected_by_event):
            row = filter_request(source.request("validation", index), selected_by_event[index])
            audit_request(row, validation_targets, arrays, source_manifest)
            yield row
    info = export_requests(rows(), args.raw_out, "validation", questions)
    for key in keys:
        if info["labels"][key]["class_counts"] != selections[key]["selected_class_counts"]:
            raise ValueError("Exported class counts changed")
    # Read the bytes back for an independent persisted identity/label/history audit.
    audited = 0
    for row in iter_jsonl(args.raw_out / "validation.jsonl"):
        audit_request(row, validation_targets, arrays, source_manifest)
        audited += len(row["questions"])
    if audited != info["n_questions"]:
        raise ValueError("Persisted question count changed")
    del source
    gc.collect()
    filtered_schema = {**schema, "binary": {k: v for k, v in schema["binary"].items() if k in keys},
                       "ordinal": {k: v for k, v in schema["ordinal"].items() if k in keys}}
    write_json(args.raw_out / "schema.json", filtered_schema)
    write_json(args.raw_out / "questions.json", questions)
    audit = {"status": "PASS", "audited_questions": audited,
             "source_labels_and_qids_equal": True, "source_history_bounds_and_users_equal": True,
             "histories_strictly_past_before_split_cutoff": True,
             "history_cutoff_exclusive": source_manifest["splits"]["validation"]["history_cutoff_exclusive"],
             "overlap_selected_target_events_with_COMPLETE_source_split": overlap,
             "source_target_files_sha256": target_hashes,
             "no_replacement_per_event_action": True, "model_predictions_never_read": True}
    write_json(args.raw_out / "audit.json", audit)
    code_paths = (Path(__file__), ROOT / "src/kev_usersim/balancing.py",
                  ROOT / "src/kev_usersim/data.py", ROOT / "scripts/prepare_kuaisar_kev_balanced.py")
    manifest = {"dataset": "KuaiSAR balanced validation", "version": args.raw_out.name,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "source_directory": str(args.source.resolve()),
                "source_manifest_sha256": sha256_file(args.source / "manifest.json"),
                "source_split": "validation", "action_keys": keys, "excluded_question_keys": sorted(EXCLUDED),
                "source_question_ids": {key: source_manifest["action_keys"].index(key) for key in keys},
                "splits": {"validation": info}, "history_max": 64,
                "selection_sha256": sha256_file(args.raw_out / "selection.json"),
                "audit_sha256": sha256_file(args.raw_out / "audit.json"),
                "selection_policy": selection["method"], "binary_class_distribution": [0.5, 0.5],
                "ordinal_class_distribution": [1 / 6] * 6,
                "record_policy": "Selected questions grouped by original validation exposure; native cache independently scores each question",
                "state_policy": "Original candidate, frozen strictly-past validation history, canonical options and source question IDs preserved",
                "limitations": ["Balanced validation measures class-balanced performance; it does not estimate population event probabilities or natural-distribution accuracy.",
                                "Six classes cannot each occupy 20 percent; each class has exactly one sixth.",
                                "Different action questions can share an exposure; no event/action pair is repeated.",
                                "No MMLU validation questions are included."],
                "code_sha256": {str(path.relative_to(ROOT)): sha256_file(path) for path in code_paths}}
    write_json(args.raw_out / "manifest.json", manifest)
    write_json(args.raw_out / "COMPLETE", {"manifest_sha256": sha256_file(args.raw_out / "manifest.json")})
    (args.raw_out / "PREPARING.json").unlink()
    print(json.dumps({"event": "raw_complete", "n_questions": info["n_questions"],
                      "n_exposures": info["n_exposures"], "n_users": info["n_users"]}), flush=True)
    return manifest


def prepare_cache(args, raw):
    from decider_usersim.data import TokenizedQuestions, iter_requests, write_tokenized_split
    from transformers import AutoTokenizer
    reference = json.loads((args.protocol_reference / "manifest.json").read_text())
    if json.loads((args.protocol_reference / "COMPLETE").read_text())["manifest_sha256"] != sha256_file(args.protocol_reference / "manifest.json"):
        raise ValueError("Reference cache manifest changed")
    tokenizer_directory = Path(reference["tokenizer_directory"])
    for name, expected in reference["tokenizer_files_sha256"].items():
        if sha256_file(tokenizer_directory / name) != expected:
            raise ValueError(f"Reference tokenizer changed: {name}")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "vendor/decider", text=True).strip()
    if head != reference["decider_repository_head"]:
        raise ValueError("Upstream prompt repository changed")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_directory, local_files_only=True)
    if tokenizer.pad_token_id != reference["pad_token_id"] or type(tokenizer).__name__ != reference["tokenizer_class"]:
        raise ValueError("Reference tokenizer identity changed")
    if (reference["max_length"] != 8192 or reference["layout"] != "plain"
            or reference["prompt_order"] != "state_first" or reference["isolated"]):
        raise ValueError("Unsupported reference protocol")
    args.cache_out.mkdir(parents=True)
    write_json(args.cache_out / "PREPARING.json", {"created_at": datetime.now(timezone.utc).isoformat()})
    started, last = time.monotonic(), [0.0]
    def progress(info):
        now = time.monotonic()
        if now - last[0] >= 20:
            print(json.dumps({"event": "tokenizing", **info, "elapsed_s": round(now - started, 2)}), flush=True)
            last[0] = now
    expected = raw["splits"]["validation"]
    info = write_tokenized_split(iter_requests(args.raw_out / "validation.jsonl"), args.cache_out,
                                "validation", tokenizer, max_length=8192, batch_size=args.batch_size,
                                expected_records=expected["n_records"], expected_questions=expected["n_questions"],
                                progress=progress)
    if info["labels"] != expected["labels"]:
        raise ValueError("Tokenization changed gold class counts")
    info["source_sha256"] = expected["sha256"]
    manifest = {**{key: reference[key] for key in PROTOCOL_KEYS},
                "dataset": "Decider native KuaiSAR balanced validation only", "version": args.cache_out.name,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "source_directory": str(args.raw_out.resolve()),
                "source_manifest_sha256": sha256_file(args.raw_out / "manifest.json"),
                "protocol_reference": str(args.protocol_reference.resolve()),
                "protocol_reference_manifest_sha256": sha256_file(args.protocol_reference / "manifest.json"),
                "action_keys": raw["action_keys"], "source_question_ids": raw["source_question_ids"],
                "validation_policy": "binary 1000 per class; ordinal 333 per class; selection independent of model",
                "splits": {"validation": info}, "elapsed_seconds": round(time.monotonic() - started, 3),
                "code_sha256": {str(path.relative_to(ROOT)): sha256_file(path) for path in
                    (Path(__file__), ROOT / "src/decider_usersim/data.py", ROOT / "vendor/decider/decider/prompt.py",
                     ROOT / "vendor/decider/decider/systemone.py")}}
    write_json(args.cache_out / "manifest.json", manifest)
    write_json(args.cache_out / "COMPLETE", {"manifest_sha256": sha256_file(args.cache_out / "manifest.json")})
    try:
        dataset = TokenizedQuestions(args.cache_out, "validation")
        for index in range(len(dataset)):
            item = dataset[index]
            if item["metadata"]["split"] != "validation" or item["metadata"]["label"] != item["golds"][0]:
                raise ValueError("Invalid native validation identity or label")
    except BaseException:
        (args.cache_out / "COMPLETE").unlink()
        raise
    (args.cache_out / "PREPARING.json").unlink()
    print(json.dumps({"event": "complete", "cache": str(args.cache_out),
                      "manifest_sha256": sha256_file(args.cache_out / "manifest.json"),
                      "n_questions": len(dataset), "sequence_length": info["sequence_length"],
                      "context": info["context"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/processed/kuaisar_temporal_v1")
    parser.add_argument("--raw-out", type=Path, default=ROOT / "data/processed/kuaisar_validation_balanced_v1")
    parser.add_argument("--cache-out", type=Path, default=ROOT / "data/processed/decider_validation_balanced_8k_v1")
    parser.add_argument("--protocol-reference", type=Path, default=ROOT / "data/processed/decider_kuaisar_balanced100k_mmlu10k_8k_v2_uniform")
    parser.add_argument("--binary-per-action", type=int, default=2000)
    parser.add_argument("--ordinal-per-action", type=int, default=1998)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--tokenizer-workers", type=int, default=4)
    args = parser.parse_args()
    if (args.binary_per_action < 2 or args.binary_per_action % 2
            or args.ordinal_per_action < 6 or args.ordinal_per_action % 6
            or args.batch_size < 1 or args.tokenizer_workers < 1):
        parser.error("Counts must be positive multiples of class count; worker/batch counts must be positive")
    if args.raw_out.exists() or args.cache_out.exists():
        raise FileExistsError("Choose new immutable output directories")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Preparation is CPU only; set CUDA_VISIBLE_DEVICES=''")
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = str(args.tokenizer_workers)
    raw = prepare_raw(args)
    prepare_cache(args, raw)


if __name__ == "__main__":
    main()
