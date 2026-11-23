#!/usr/bin/env python3
"""Build the six-domain frozen benchmark from the original sealed JSONL pair.

CPU only. Source files are supplied explicitly and never changed. Optional
native-token verification requires the separately licensed Decider tokenizer;
neither tokenizer nor weights are copied into the portable benchmark.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

COUNTS = {"amazon_books": 2985, "amazon_movies": 3510,
          "google_local_2021_new_york": 10000, "kuairec": 4800,
          "mind": 4000, "tenrec": 2400}
SOURCE_INPUT_SHA = "4dcacb91def4b355bf01a98a1d40712bc3646aa89877cb45f5c803ceaddb6580"
SOURCE_LABEL_SHA = "69a05b84ae655ef36c17d95bdc3e9bbf80433c4e3d543528bca4c1879199f4f5"
TOKENIZER_SHA = "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"
FORBIDDEN = {"label", "labels", "label_index", "answer_index", "correct_index",
             "gold", "golds", "ground_truth", "_provenance", "review_text",
             "target_rating", "target_feedback", "target_review"}
TARGET_FORBIDDEN = FORBIDDEN | {"rating", "review", "feedback", "click", "like",
                                "follow", "share", "watch_ratio", "watch_time"}
MODEL_FIELDS = ("context_prefix", "history_lines", "question", "options",
                "option_values", "ordered")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def jbytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def jhash(value):
    return hashlib.sha256(jbytes(value)).hexdigest()


def thash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def emit(handle, value):
    handle.write(jbytes(value) + b"\n")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")


def visible_context(row):
    return row["context_prefix"] + ("\n" + "\n".join(row["history_lines"])
                                    if row["history_lines"] else "")


def native_suffix(row):
    return ("\n\nQuestion: " + row["question"] + "\nOptions:" +
            "".join("\n(" + chr(65 + i) + ") " + value
                    for i, value in enumerate(row["options"])) + "\nAnswer: (")


def decision_hash(row):
    """Hash the exact information presented to a model, independent of transport."""
    return jhash({"context": visible_context(row), **{
        key: row[key] for key in ("question", "options", "option_values", "ordered")}})


def forbid_keys(value, forbidden):
    if isinstance(value, dict):
        require(not set(value).intersection(forbidden), "Forbidden field in exported inference data")
        for child in value.values():
            forbid_keys(child, forbidden)
    elif isinstance(value, list):
        for child in value:
            forbid_keys(child, forbidden)


def quantiles(values):
    values = sorted(values)
    def q(p):
        x = (len(values) - 1) * p
        low, high = math.floor(x), math.ceil(x)
        return values[low] + (values[high] - values[low]) * (x - low)
    return {"n": len(values), "min": values[0], "p25": q(.25),
            "median": q(.5), "p75": q(.75), "p95": q(.95),
            "max": values[-1], "mean": sum(values) / len(values),
            "at_least_50": sum(value >= 50 for value in values)}


def compress_chunks(source, destination, rows_per_chunk):
    destination.mkdir(parents=True)
    chunks, writer, handle, count, current_rows = [], None, None, 0, 0
    def close_chunk():
        if writer is None:
            return
        writer.close()
        handle.close()
        require(current_path.stat().st_size < 30_000_000, "Compressed chunk exceeds 30 MB")
        chunks.append({"path": str(current_path.relative_to(source.parent.parent)),
                       "rows": current_rows, "bytes": current_path.stat().st_size,
                       "sha256": sha(current_path)})
    with source.open("rb") as reader:
        for raw in reader:
            if count % rows_per_chunk == 0:
                close_chunk()
                current_path = destination / ("part-%05d.jsonl.gz" % (count // rows_per_chunk))
                handle = current_path.open("wb")
                writer = gzip.GzipFile(filename="", mode="wb", fileobj=handle,
                                       compresslevel=6, mtime=0)
                current_rows = 0
            writer.write(raw)
            count += 1
            current_rows += 1
    close_chunk()
    return chunks


def build(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    source_inputs, source_labels = args.source_inputs.resolve(), args.source_labels.resolve()
    root = args.output_root.resolve()
    data = root / "data"
    audit = root / "audit"
    require(not data.exists(), "Refusing to replace existing exported data")
    require(sha(source_inputs) == SOURCE_INPUT_SHA, "Frozen input source SHA differs")
    require(sha(source_labels) == SOURCE_LABEL_SHA, "Frozen label source SHA differs")
    root.mkdir(parents=True, exist_ok=True)
    data.mkdir()
    audit.mkdir(exist_ok=True)
    labels = {}
    with source_labels.open("rb") as handle:
        for raw in handle:
            value = json.loads(raw)
            require(value["row_uid"] not in labels, "Duplicate source label UID")
            labels[value["row_uid"]] = value
    require(len(labels) == 31695, "Source label cardinality differs")
    tokenizer = None
    if args.native_tokenizer:
        require(sha(args.native_tokenizer) == TOKENIZER_SHA, "Native tokenizer identity differs")
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.native_tokenizer))
    domains = {d: {"visible_history": [], "original_history": [], "context_chars": [],
                   "native_tokens": [], "users": set()} for d in COUNTS}
    tasks, seen, identities = {}, set(), []
    proofs = collections.Counter()
    source_count, n, token_verified = 0, 0, 0
    with (data / "inputs.jsonl").open("wb") as inputs, \
         (data / "labels.jsonl").open("wb") as truth, \
         (audit / "per_row_bridge.jsonl").open("wb") as bridge:
        with source_inputs.open("rb") as handle:
            for raw in handle:
                source_count += 1
                source = json.loads(raw)
                domain = source["domain"]
                if domain not in COUNTS:
                    require(domain == "kuairand", "Unexpected excluded source domain")
                    continue
                uid = source["row_uid"]
                require(uid not in seen, "Duplicate selected source UID")
                require(source["id"] == uid and source["dataset"] == domain, "Original identity mismatch")
                seen.add(uid)
                meta = source["metadata_sanitized"]
                context = visible_context(source)
                require(thash(context) == meta["visible_context_sha256"], "Source visible context SHA differs")
                require(len(source["history_lines"]) == meta["visible_history_count"], "History count differs")
                require(meta["history_order"] == "oldest_first" and meta["partial_history_lines"] == 0,
                        "Expected complete oldest-first historical rows")
                require(len(source["history_lines"]) >= 50, "Frozen source lost long-history eligibility")
                forbid_keys(source["target_item"], TARGET_FORBIDDEN)
                gt = labels[uid]
                k = len(source["options"])
                require(gt["n_options"] == k and type(gt["label_index"]) is int and
                        0 <= gt["label_index"] < k, "GT option mapping differs")
                require(len(source["option_values"]) == k and
                        len(set(map(str, source["option_values"]))) == k, "Ambiguous option values")
                task_key = domain + "__" + source["task"]
                semantic = {key: source[key] for key in ("domain", "task", "question", "options", "option_values", "ordered")}
                if task_key not in tasks:
                    tasks[task_key] = {**semantic, "n": 0, "label_counts": [0] * k}
                require(all(tasks[task_key][key] == value for key, value in semantic.items()),
                        "Task semantics vary within a task")
                tasks[task_key]["n"] += 1
                tasks[task_key]["label_counts"][gt["label_index"]] += 1
                proof = gt["_provenance"]["history_time_proof"]
                proofs[domain + "__" + proof] += 1
                # Rating native contexts contain only static target metadata and earlier observed ratings.
                if source["task"] == "rating":
                    history = [json.loads(line) for line in source["history_lines"]]
                    target_time = gt["_provenance"]["target_timestamp"]
                    times = [event["timestamp"] for event in history]
                    require(times == sorted(times) and all(t < target_time for t in times),
                            "Future or nonchronological rating history")
                    require(all(event["rating"] in source["option_values"] for event in history),
                            "Historical rating outside task options")
                user_hash = "u_" + jhash(["usersim-six-domain-v1", domain, source["user_id"]])[:32]
                row = {"row_uid": uid, "domain": domain, "task": source["task"],
                       "user_hash": user_hash,
                       **{key: source[key] for key in MODEL_FIELDS},
                       "target_item": source["target_item"],
                       "history_count": len(source["history_lines"]),
                       "history_order": meta["history_order"],
                       "context_sha256": thash(context),
                       "input_sha256": decision_hash(source)}
                forbid_keys(row, FORBIDDEN)
                native_ids = None
                if tokenizer:
                    native_ids = (tokenizer.encode("Context:\n" + context, add_special_tokens=False).ids +
                                  tokenizer.encode(native_suffix(source), add_special_tokens=False).ids)
                    require(jhash(native_ids) == meta["native_input_ids_sha256"],
                            "Native token roundtrip differs for " + uid)
                    token_verified += 1
                native_prompt_sha = thash("Context:\n" + context + native_suffix(source))
                evidence = {"row_uid": uid, "domain": domain, "task": source["task"],
                            "source_row_number": source_count - 1,
                            "native_index": meta["native_index"],
                            "source_input_line_sha256": hashlib.sha256(raw).hexdigest(),
                            "source_input_object_sha256": jhash(source),
                            "exported_input_object_sha256": jhash(row),
                            "decision_input_sha256": row["input_sha256"],
                            "context_sha256": row["context_sha256"],
                            "history_lines_sha256": jhash(source["history_lines"]),
                            "native_prompt_text_sha256": native_prompt_sha,
                            "native_input_ids_sha256": meta["native_input_ids_sha256"],
                            "native_tokens": len(native_ids) if native_ids is not None else None,
                            "native_token_roundtrip_verified": native_ids is not None,
                            "visible_history_count": row["history_count"],
                            "original_history_count": meta["original_history_count"],
                            "history_time_proof": proof,
                            "same_uid_options_question_context_history_target_verified": True}
                emit(inputs, row)
                emit(truth, {"row_uid": uid, "label_index": gt["label_index"], "n_options": k})
                emit(bridge, evidence)
                stat = domains[domain]
                stat["visible_history"].append(row["history_count"])
                stat["original_history"].append(meta["original_history_count"])
                stat["context_chars"].append(len(context))
                if native_ids is not None:
                    stat["native_tokens"].append(len(native_ids))
                stat["users"].add(user_hash)
                identities.append([uid, domain, source["task"], row["input_sha256"]])
                n += 1
                if n % 1000 == 0:
                    print(json.dumps({"event": "export_progress", "rows": n,
                                      "domain": domain, "native_tokens_checked": token_verified}), flush=True)
    require(source_count == 31695 and n == sum(COUNTS.values()), "Selected cohort cardinality differs")
    require({d: len(s["visible_history"]) for d, s in domains.items()} == COUNTS,
            "Frozen six-domain coverage differs")
    for task in tasks.values():
        require(len(set(task["label_counts"])) == 1, "Frozen task class balance differs")
    public_stats = {domain: {"n": len(s["visible_history"]), "n_users": len(s["users"]),
                            **{key: quantiles(values) for key, values in s.items()
                               if key != "users" and values}}
                    for domain, s in domains.items()}
    csv_fields = ["domain", "task", "option_index", "option_text", "option_value", "n", "proportion"]
    with (audit / "class_distribution.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for task in tasks.values():
            for i, count in enumerate(task["label_counts"]):
                writer.writerow({"domain": task["domain"], "task": task["task"], "option_index": i,
                                 "option_text": task["options"][i], "option_value": task["option_values"][i],
                                 "n": count, "proportion": count / task["n"]})
    compressed = {}
    for kind in ("inputs", "labels"):
        compressed[kind] = compress_chunks(data / (kind + ".jsonl"), data / "chunks" / kind, args.chunk_rows)
    file_specs = {name: {"path": "data/" + name, "rows": n,
                         "bytes": (data / name).stat().st_size, "sha256": sha(data / name)}
                  for name in ("inputs.jsonl", "labels.jsonl")}
    report = {"schema_version": 1, "status": "PASS", "n_questions": n,
              "source_input_rows": source_count, "excluded": {"kuairand": 4000},
              "domain_counts": COUNTS, "domains": public_stats, "tasks": tasks,
              "source_sha256": {"inputs.jsonl": SOURCE_INPUT_SHA, "labels.jsonl": SOURCE_LABEL_SHA},
              "ordered_uid_decision_identity_sha256": jhash(identities),
              "native_token_roundtrip_rows": token_verified,
              "native_tokenizer_sha256": TOKENIZER_SHA if tokenizer else None,
              "temporal_proofs": dict(proofs),
              "all_UIDs_once": True, "all_model_visible_information_preserved": True,
              "all_targets_feedback_free": True, "minimum_visible_history_at_least_50": True,
              "raw_user_id_field_exported": False,
              "original_UIDs_retained_and_may_embed_pseudonymous_user_identifiers": True,
              "source_absolute_paths_exported": False,
              "credential_files_read": False, "network_calls": False, "GPU_used": False,
              "comparison_boundary": "Same frozen UIDs, tasks, original option order, exact previously native-token-packed visible history, target and question. Native token identity is checked with the original tokenizer; API tokenizers, wrappers, likelihoods, reasoning budgets and model pretraining differ. Do not truncate exported history or silently change the cohort.",
              "selection": "No new sampling, balancing, splitting, filtering, or historical-data extension. This is a class-balanced long-history benchmark, not the natural exposure population.",
              "not_a_future_user_simulation": "Single future response conditional on the supplied target item; not next-item retrieval and not the separate five-step cohort.",
              "files": file_specs}
    write_json(audit / "data_audit.json", report)
    write_json(data / "task_specs.json", {key: {k: v for k, v in task.items() if k != "label_counts"}
                                          for key, task in tasks.items()})
    write_json(data / "EXPECTED_HASHES.json", {"inputs": file_specs["inputs.jsonl"]["sha256"],
                                              "labels": file_specs["labels.jsonl"]["sha256"]})
    write_json(data / "MANIFEST.json", {"schema_version": 1, "status": "PASS",
               "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
               "n_questions": n, "domain_counts": COUNTS, "files": file_specs,
               "task_specs": {key: {k: v for k, v in task.items() if k != "label_counts"}
                              for key, task in tasks.items()},
               "chunks": compressed, "source_sha256": report["source_sha256"],
               "ordered_uid_decision_identity_sha256": report["ordered_uid_decision_identity_sha256"],
               "context_reconstruction": "context_prefix + newline + newline.join(history_lines)",
               "decision_hash": "SHA256 of canonical sorted compact UTF-8 JSON {context,question,options,option_values,ordered}",
               "GT_isolation": "Only labels.jsonl contains target labels. Never put labels, audit distributions, identifiers or provenance into model messages.",
               "native_tokenizer_distributed": False})
    write_json(audit / "DATA_COMPLETE.json", {"status": "PASS", "n_questions": n,
               "manifest_sha256": sha(data / "MANIFEST.json"), "data_audit_sha256": sha(audit / "data_audit.json"),
               "per_row_bridge_sha256": sha(audit / "per_row_bridge.jsonl"),
               "build_script_sha256": sha(Path(__file__)), "native_token_roundtrip_rows": token_verified})
    print(json.dumps({"event": "complete", "status": "PASS", "rows": n,
                      "domain_counts": COUNTS, "native_token_roundtrip_rows": token_verified,
                      "manifest_sha256": sha(data / "MANIFEST.json")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-inputs", required=True, type=Path)
    parser.add_argument("--source-labels", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--native-tokenizer", type=Path,
                        help="Optional original tokenizer.json; enables exact native token hash checks")
    parser.add_argument("--chunk-rows", type=int, default=1000)
    args = parser.parse_args()
    require(args.chunk_rows > 0, "chunk-rows must be positive")
    build(args)


if __name__ == "__main__":
    main()
