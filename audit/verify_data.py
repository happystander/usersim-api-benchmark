#!/usr/bin/env python3
"""Independently verify a complete local export without model, GPU or network."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    data = root / "data"
    manifest = json.loads((data / "MANIFEST.json").read_text())
    complete = json.loads((root / "audit/DATA_COMPLETE.json").read_text())
    check(digest(data / "MANIFEST.json") == complete["manifest_sha256"], "Manifest seal differs")
    bridge_path = root / "audit/per_row_bridge.jsonl"
    check(digest(bridge_path) == complete["per_row_bridge_sha256"], "Per-row bridge seal differs")
    for entry in manifest["files"].values():
        path = root / entry["path"]
        check(path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"],
              "Whole-file identity differs: " + entry["path"])
    for kind, chunks in manifest["chunks"].items():
        h, total = hashlib.sha256(), 0
        for entry in chunks:
            path = root / entry["path"]
            check(path.stat().st_size == entry["bytes"] < 30_000_000 and digest(path) == entry["sha256"],
                  "Compressed chunk identity/size differs")
            count = 0
            with gzip.open(path, "rb") as handle:
                for raw in handle:
                    h.update(raw)
                    count += 1
            check(count == entry["rows"], "Compressed chunk cardinality differs")
            total += count
        check(total == manifest["n_questions"] and h.hexdigest() == manifest["files"][kind + ".jsonl"]["sha256"],
              "Concatenated chunks do not recover the exact whole JSONL")
    inputs, labels, bridges = {}, {}, {}
    for filename, destination in [(data / "inputs.jsonl", inputs), (data / "labels.jsonl", labels),
                                  (bridge_path, bridges)]:
        with filename.open("rb") as handle:
            for raw in handle:
                row = json.loads(raw)
                uid = row["row_uid"]
                check(uid not in destination, "Duplicate UID")
                destination[uid] = row
    check(inputs.keys() == labels.keys() == bridges.keys() and len(inputs) == manifest["n_questions"],
          "Input/label/native bridge UID coverage differs")
    counts, classes, native_receipts = Counter(), {}, 0
    forbidden = {"label", "label_index", "answer_index", "correct_index", "ground_truth", "_provenance",
                 "user_id", "review_text", "target_rating", "target_feedback"}
    target_forbidden = forbidden | {"rating", "review", "feedback", "click", "like", "share", "follow", "watch_ratio"}
    for uid, row in inputs.items():
        context = row["context_prefix"] + "\n" + "\n".join(row["history_lines"])
        check(not set(row).intersection(forbidden), "GT or original user_id field in input")
        check(not set(row["target_item"]).intersection(target_forbidden), "Target feedback exposed")
        check(row["history_count"] == len(row["history_lines"]) >= 50, "Visible history count differs")
        check(hashlib.sha256(context.encode()).hexdigest() == row["context_sha256"], "Context SHA differs")
        decision = {"context": context, **{key: row[key] for key in ("question", "options", "option_values", "ordered")}}
        check(object_hash(decision) == row["input_sha256"] == bridges[uid]["decision_input_sha256"],
              "Decision hash bridge differs")
        check(object_hash(row) == bridges[uid]["exported_input_object_sha256"], "Exported row identity differs")
        if bridges[uid]["native_token_roundtrip_verified"]:
            native_receipts += 1
        label = labels[uid]
        check(set(label) == {"row_uid", "label_index", "n_options"}, "Unexpected label metadata")
        k = len(row["options"])
        check(k == label["n_options"] == len(row["option_values"]) and 0 <= label["label_index"] < k,
              "Option/label mapping differs")
        counts[row["domain"]] += 1
        key = row["domain"] + "__" + row["task"]
        classes.setdefault(key, [0] * k)[label["label_index"]] += 1
    check(dict(counts) == manifest["domain_counts"], "Frozen domain counts differ")
    check(all(len(set(value)) == 1 for value in classes.values()), "Frozen per-task class balance differs")
    check(native_receipts == complete["native_token_roundtrip_rows"], "Native verification receipt coverage differs")
    check(native_receipts in (0, len(bridges)), "Partially verified native cohort")
    result = {"schema_version": 1, "status": "PASS", "n_questions": len(inputs),
              "domain_counts": dict(counts), "class_counts": classes,
              "gzip_chunks_restore_exact_JSONL": True,
              "UID_GT_and_native_bridge_coverage_exact": True,
              "native_token_roundtrip_receipts": native_receipts,
              "all_model_inputs_target_feedback_free": True,
              "context_input_row_hashes_verified": True,
              "credentials_read": False, "API_calls": False, "GPU_used": False}
    (root / "audit/INDEPENDENT_DATA_VERIFICATION.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
