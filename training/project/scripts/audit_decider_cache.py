#!/usr/bin/env python3
"""Independently audit cached native prompts without loading a model or GPU."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor/decider")]

import numpy as np
from decider.prompt import build, MAX_OPTIONS
from decider.systemone import render_question, render_state
from decider_usersim.data import TokenizedQuestions, sha256_file


class CanonicalOrder:
    def shuffle(self, values):
        pass

    def sample(self, values, count):
        raise AssertionError("Independent audit forbids subsampling")


def expected_question(spec):
    kind = spec["type"]
    label = spec["label"]
    if kind == "noul":
        assert type(label) is bool
        return int(label), 2, [False, True]
    if kind == "score":
        assert type(label) is int and isinstance(spec["criteria"], list)
        assert 0 <= label < len(spec["criteria"])
        return label, len(spec["criteria"]), list(range(len(spec["criteria"])))
    assert kind == "choice" and isinstance(spec["criteria"], dict)
    names = list(spec["criteria"])
    assert label in names
    return names.index(label), len(names), names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/decider_kuaisar_balanced100k_mmlu10k_8k_v1")
    parser.add_argument("--source", type=Path, default=ROOT / "data/processed/kev_kuaisar_balanced100k_mmlu10k_v1")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "data/models/decider_2b_v8")
    parser.add_argument("--encoder-snapshot", type=Path, default=ROOT / "configs/decider_data_cache_source")
    parser.add_argument("--out", type=Path, default=ROOT / "results/decider_cache_audit.json")
    parser.add_argument("--balanced-validation", action="store_true",
                        help="Audit the separate 19996-question class-balanced validation cache")
    args = parser.parse_args()
    started = time.monotonic()
    manifest = json.loads((args.data / "manifest.json").read_text())
    complete = json.loads((args.data / "COMPLETE").read_text())
    source_manifest = json.loads((args.source / "manifest.json").read_text())
    temporal_arrays, temporal_targets, temporal_manifest = {}, {}, {}
    selected_events, selected_pairs = set(), set()
    if args.balanced_validation:
        assert source_manifest["source_split"] == "validation"
        temporal = Path(source_manifest["source_directory"])
        assert sha256_file(temporal / "manifest.json") == source_manifest["source_manifest_sha256"]
        temporal_manifest = json.loads((temporal / "manifest.json").read_text())
        temporal_arrays = {key: np.load(temporal / f"{key}.npy", mmap_mode="r")
                           for key in ("labels", "user_id", "time_ms", "date")}
        for split in ("train", "validation", "calibration", "test"):
            path = temporal / f"{split}_targets.npy"
            assert sha256_file(path) == temporal_manifest["splits"][split]["targets_sha256"]
            temporal_targets[split] = np.load(path, mmap_mode="r")
    assert sha256_file(args.data / "manifest.json") == complete["manifest_sha256"]
    assert sha256_file(args.source / "manifest.json") == manifest["source_manifest_sha256"]
    assert manifest["max_length"] == 8192 and manifest["layout"] == "plain"
    assert manifest["prompt_order"] == "state_first" and manifest["isolated"] is False
    encoder_versions = {}
    for name, expected in manifest["code_sha256"].items():
        current = ROOT / name
        archived = args.encoder_snapshot / name
        if current.exists() and sha256_file(current) == expected:
            encoder_versions[name] = "current file matches generating version"
        else:
            assert archived.exists() and sha256_file(archived) == expected, name
            encoder_versions[name] = "immutable encoder snapshot matches generating version"
    for name, expected in manifest["tokenizer_files_sha256"].items():
        assert sha256_file(args.tokenizer / name) == expected, name
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    assert tokenizer.pad_token_id == manifest["pad_token_id"]
    samples = []
    coverage = set()
    sampled_tasks = set()
    split_reports = {}
    expected_splits = (("validation", 19996),) if args.balanced_validation else (("train", 110000), ("validation", 20190))
    if args.balanced_validation:
        assert set(manifest["splits"]) == {"validation"}
        labels = manifest["splits"]["validation"]["labels"]
        binary = {"click", "like", "follow", "share", "complete_view", "short_view", "over_duration", "long_view"}
        assert set(labels) == binary | {"watch_time", "watch_ratio"}
        for key in binary:
            assert labels[key]["class_counts"] == [1000, 1000]
        for key in ("watch_time", "watch_ratio"):
            assert labels[key]["class_counts"] == [333] * 6
    for split, expected_count in expected_splits:
        info = manifest["splits"][split]
        assert info["n_questions"] == info["n_records"] == expected_count
        assert info["source_sha256"] == source_manifest["splits"][split]["sha256"]
        verified_files = {}
        for name, entry in info["files"].items():
            path = args.data / entry["file"]
            assert path.stat().st_size == entry["bytes"] and sha256_file(path) == entry["sha256"], path
            verified_files[name] = entry["sha256"]
        arrays = {name: np.load(args.data / entry["file"], mmap_mode="r") for name, entry in info["files"].items()
                  if name not in ("tokens", "metadata")}
        tokens = np.memmap(args.data / info["files"]["tokens"]["file"], dtype="<u4", mode="r")
        assert len(arrays["token_offsets"]) == expected_count + 1
        assert arrays["token_offsets"][0] == 0 and arrays["token_offsets"][-1] == len(tokens) == info["n_tokens"]
        assert all(len(value) == expected_count for name, value in arrays.items() if name != "token_offsets")
        assert np.array_equal(np.diff(arrays["token_offsets"]), arrays["lengths"])
        assert np.all((arrays["lengths"] > 0) & (arrays["lengths"] <= 8192))
        assert np.array_equal(arrays["slots"], arrays["lengths"] - 1)
        assert np.all((arrays["golds"] >= 0) & (arrays["golds"] < arrays["nopts"]))
        token_max = 0
        for begin in range(0, len(tokens), 4_000_000):
            token_max = max(token_max, int(tokens[begin:begin + 4_000_000].max()))
        assert token_max < len(tokenizer)
        source_hash = hashlib.sha256()
        rows = 0
        source_records = 0
        source_class_counts = defaultdict(Counter)
        domains, tasks, truncated = Counter(), Counter(), Counter()
        even_samples = set(np.linspace(0, expected_count - 1, 8, dtype=int).tolist())
        metadata_path = args.data / info["files"]["metadata"]["file"]
        with (args.source / f"{split}.jsonl").open("rb") as requests, metadata_path.open("rb") as metadata_file:
            for source_index, source_line in enumerate(requests):
                source_hash.update(source_line)
                request = json.loads(source_line)
                original_meta = request["_meta"]
                if args.balanced_validation:
                    assert original_meta["split"] == "validation" and original_meta["source"] == "KuaiSAR/validation"
                    event, begin, end = map(int, temporal_targets["validation"][original_meta["example_index"]])
                    assert (original_meta["event_id"], original_meta["history_start_event"],
                            original_meta["history_end_event_exclusive"]) == (event, begin, end)
                    assert original_meta["history_count"] == end - begin
                    assert original_meta["user_id"] == int(temporal_arrays["user_id"][event])
                    assert original_meta["target_time_ms"] == int(temporal_arrays["time_ms"][event])
                    assert np.all(temporal_arrays["user_id"][begin:end] == temporal_arrays["user_id"][event])
                    assert np.all(temporal_arrays["time_ms"][begin:end] < temporal_arrays["time_ms"][event])
                    assert np.all(temporal_arrays["date"][begin:end] < temporal_manifest["splits"]["validation"]["history_cutoff_exclusive"])
                    selected_events.add(event)
                if split == "train":
                    assert len(request["questions"]) == 1
                for key, spec in request["questions"].items():
                    assert key not in {"search", "search_item_related"}
                    assert metadata_file.tell() == int(arrays["metadata_offsets"][rows])
                    cached = json.loads(metadata_file.readline())
                    meta = cached["metadata"]
                    gold, count, names = expected_question(spec)
                    if args.balanced_validation:
                        qid = temporal_manifest["action_keys"].index(key)
                        assert original_meta["question_ids"][key] == qid
                        assert gold == int(temporal_arrays["labels"][event, qid])
                        assert (event, key) not in selected_pairs
                        selected_pairs.add((event, key))
                    domain = "mmlu" if original_meta.get("source") == "MMLU" else "kuaisar"
                    assert cached["task"] == key
                    expected_id = original_meta["id"]
                    if not expected_id.endswith("/question/" + key):
                        expected_id += "/question/" + key
                    assert cached["ex_id"] == expected_id
                    for name, value in original_meta.items():
                        if name != "question_ids":
                            assert meta[name] == value, (split, rows, name)
                    assert meta["question_ids"] == {key: original_meta["question_ids"][key]}
                    assert meta["question_id"] == original_meta["question_ids"][key] == manifest["source_question_ids"][key]
                    assert meta["question_key"] == key and meta["source_record_index"] == source_index
                    assert meta["label"] == gold == arrays["golds"][rows]
                    assert meta["original_label"] == spec["label"] and type(meta["original_label"]) is type(spec["label"])
                    assert meta["option_names"] == names and arrays["nopts"][rows] == count
                    assert meta["domain"] == domain and meta["qtype"] == spec["type"] and meta["isolated"] is False
                    assert meta["context_budget"] + meta["question_option_tokens"] == 8192
                    assert meta["context_kept_tokens"] == min(meta["context_original_tokens"], meta["context_budget"])
                    assert meta["context_truncated"] == (meta["context_kept_tokens"] < meta["context_original_tokens"])
                    assert arrays["lengths"][rows] == meta["context_kept_tokens"] + meta["question_option_tokens"]
                    if domain == "mmlu":
                        assert not meta["context_truncated"]
                    else:
                        assert meta["candidate_preserved"] is True
                    signature = (split, domain, spec["type"], meta["context_truncated"])
                    if rows in even_samples or signature not in coverage or ((split == "train" or args.balanced_validation) and key not in sampled_tasks):
                        samples.append((split, rows, request, key, cached))
                    coverage.add(signature)
                    sampled_tasks.add(key)
                    source_class_counts[key][gold] += 1
                    domains[domain] += 1; tasks[key] += 1; truncated[domain] += int(meta["context_truncated"])
                    rows += 1
                source_records += 1
            assert not metadata_file.readline()
        assert rows == expected_count and source_records == info["source_records"]
        assert source_hash.hexdigest() == info["source_sha256"]
        assert dict(domains) == info["records_by_domain"] and dict(tasks) == info["records_by_task"]
        assert dict(truncated) == info["context"]["rows_truncated_by_domain"]
        for key, value in info["labels"].items():
            assert [source_class_counts[key][i] for i in range(len(value["class_counts"]))] == value["class_counts"]
            assert sum(source_class_counts[key].values()) == value["valid"]
        split_reports[split] = {"status": "PASS", "rows": rows, "source_records": source_records,
                               "records_by_domain": dict(domains), "records_by_task": dict(tasks),
                               "sequence_length": info["sequence_length"], "context": info["context"],
                               "token_id_max": token_max, "all_source_labels_qids_identity_metadata_verified": True,
                               "all_lengths_slots_offsets_verified": True, "files_sha256": verified_files}
        print(json.dumps({"event": "split_audited", "split": split, "rows": rows}), flush=True)
    sample_reports = []
    datasets = {split: TokenizedQuestions(args.data, split) for split in split_reports}
    for split, index, request, key, cached_metadata in samples:
        gold, nopts, _ = expected_question(request["questions"][key])
        spec = {name: value for name, value in request["questions"][key].items()
                if name in ("type", "instructions", "criteria")}
        spec["isolated"] = False
        rendered = render_question(spec)
        question = SimpleNamespace(text=rendered["question"], options=rendered["options"], gold=gold)
        example = SimpleNamespace(context="", qs=[question])
        suffix = build(example, tokenizer, rng=CanonicalOrder(), max_options=MAX_OPTIONS,
                       max_ctx_tokens=0, layout="state_first", chat=None)
        example.context = render_state(request["state"])
        budget = 8192 - len(suffix["ids"])
        native = build(example, tokenizer, rng=CanonicalOrder(), max_options=MAX_OPTIONS,
                       max_ctx_tokens=budget, layout="state_first", chat=None)
        cached = datasets[split][index]
        for name in ("ids", "slots", "golds", "nopts"):
            assert native[name] == cached[name], (split, index, key, name)
        assert native["perms"] == [list(range(nopts))]
        assert tokenizer.decode(cached["ids"][:cached["slots"][0] + 1]).endswith("(")
        full_state_tokens = tokenizer.encode("Context:\n" + example.context, add_special_tokens=False)
        assert len(full_state_tokens) == cached_metadata["metadata"]["context_original_tokens"]
        assert len(cached["ids"]) <= 8192 and cached["golds"] == [gold]
        sample_reports.append({"split": split, "index": index, "task": key, "domain": cached["metadata"]["domain"],
                               "qtype": cached["metadata"]["qtype"], "truncated": cached["metadata"]["context_truncated"],
                               "length": len(cached["ids"]), "native_reencoding_exact": True})
    report = {"status": "PASS", "checked_at": datetime.now(timezone.utc).isoformat(),
              "data": str(args.data.resolve()), "manifest_sha256": complete["manifest_sha256"],
              "source_manifest_sha256": manifest["source_manifest_sha256"], "splits": split_reports,
              "native_reencoded_sample_count": len(sample_reports), "native_reencoded_samples": sample_reports,
              "encoder_provenance": encoder_versions, "mmlu_truncated_rows": 0,
              "elapsed_seconds": round(time.monotonic() - started, 3), "cuda_used": False}
    if args.balanced_validation:
        overlaps = {split: int(np.isin(np.asarray(sorted(selected_events)), targets[:, 0]).sum())
                    for split, targets in temporal_targets.items() if split != "validation"}
        assert not any(overlaps.values())
        assert len(selected_pairs) == 19996
        report["temporal_source_audit"] = {"all_original_labels_and_history_bounds_verified": True,
                                           "unique_event_action_pairs": len(selected_pairs),
                                           "unique_events": len(selected_events),
                                           "overlap_with_complete_source_targets": overlaps}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "rows": {key: value["rows"] for key, value in split_reports.items()},
                      "native_reencoded_samples": len(sample_reports), "elapsed_seconds": report["elapsed_seconds"],
                      "report": str(args.out)}), flush=True)


if __name__ == "__main__":
    main()
