#!/usr/bin/env python3
"""Prepare one immutable history cache, then score a frozen Decider checkpoint.

Rating scales are explicit domain manifest data, never assumed to be 1..5.
Target ratings are labels only. No training files or weights are modified.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "vendor/decider"))
sys.path.insert(0, str(ROOT / "src"))
import evaluate_decider_benchmarks as common

QUESTION = "Based on this user's past ratings and the target item, which rating will the user give the target item?"
ATTRIBUTE_KEYS = ("main_category", "directors", "starring", "studio", "authors")
PROTOCOL = {
    "version": "native_history_rating_ood_v1", "temperature": 1.0,
    "layout": "plain state_first; one native option-letter slot",
    "options": "ascending actual numeric domain rating_values from the source manifest",
    "decision": "argmax; ties choose the first canonical rating",
    "target_fields_rendered": ["item_id", "title", "categories", "attributes"],
    "history_fields_rendered": ["timestamp", "item_id", "title", "categories", "attributes", "rating"],
    "category_policy": "optional static categories: first 8 strings, each at most 32 tokenizer tokens; no aggregates",
    "attribute_keys": list(ATTRIBUTE_KEYS),
    "attribute_policy": "optional static named attributes only; target whitelisted attributes complete; historical attribute JSON <=128 tokens by removing whole trailing list elements/fields",
    "history_time_rule": "strictly earlier than target; chronological display",
    "history_packing": "retain the newest complete interactions; remove oldest whole rows to fit",
    "target_title_truncation": "forbidden",
    "nll": "mean raw native option log-softmax NLL at T=1, no clipping",
    "mae": "absolute difference between argmax predicted numeric rating and gold numeric rating",
    "macro_f1": "all manifest rating classes, including absent predicted classes; zero division=0",
    "no_calibration": True,
}
FAILURE_DIRECTORY = None
WORKER_TOKENIZER = None


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def rating_text(value):
    return str(int(value)) if float(value).is_integer() else format(value, ".15g")


def rating_scale(manifest):
    values = manifest.get("rating_values")
    if (not isinstance(values, list) or not 2 <= len(values) <= 255
            or not all(numeric(v) for v in values) or values != sorted(set(values))):
        raise ValueError("Each domain needs 2..255 explicit, ascending, distinct finite numeric rating_values")
    if len(set(map(rating_text, values))) != len(values):
        raise ValueError("Numeric ratings must have distinct rendered options")
    return values


def validate_source_row(row, domain, values):
    if (not isinstance(row.get("id"), str) or not row["id"] or row.get("domain") != domain
            or not isinstance(row.get("user_id"), (str, int)) or isinstance(row.get("user_id"), bool)
            or not isinstance(row.get("target"), dict) or not isinstance(row.get("history"), list)
            or not row["history"]):
        raise ValueError("Invalid source identity/domain or missing eligible user history")
    target = row["target"]
    for item in [target, *row["history"]]:
        if (not numeric(item.get("timestamp")) or not isinstance(item.get("item_id"), (str, int))
                or isinstance(item.get("item_id"), bool) or not isinstance(item.get("title"), str)
                or not numeric(item.get("rating")) or item["rating"] not in values):
            raise ValueError("Item timestamp/id/title/rating does not match the declared rating scale")
        if "categories" in item and (not isinstance(item["categories"], list)
                                      or any(not isinstance(v, str) for v in item["categories"])):
            raise ValueError("Static categories must be a list of strings")
        attrs = item.get("attributes", {})
        if not isinstance(attrs, dict): raise ValueError("attributes must be a mapping")
        for key in ATTRIBUTE_KEYS:
            if key in attrs and not (isinstance(attrs[key], str) or
                                    isinstance(attrs[key], list) and all(isinstance(v, str) for v in attrs[key])):
                raise ValueError("Allowed content attributes must contain strings only")
    if any(item["timestamp"] >= target["timestamp"] for item in row["history"]):
        raise ValueError("History contains target-time or future interaction; refusing to silently remove it")
    if "metadata" in row and not isinstance(row["metadata"], dict):
        raise ValueError("metadata must be a mapping")


def clip_text(text, tokenizer, cap):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= cap: return text, False
    ids = ids[:cap]
    decoded = tokenizer.decode(ids, skip_special_tokens=False).rstrip("\ufffd")
    while len(tokenizer.encode(decoded, add_special_tokens=False)) > cap:
        ids = ids[:-1]; decoded = tokenizer.decode(ids, skip_special_tokens=False).rstrip("\ufffd")
    return decoded, True


def visible_categories(item, tokenizer):
    categories = item.get("categories", [])
    clipped = [clip_text(value, tokenizer, 32) for value in categories[:8]]
    return [value for value, _ in clipped], len(categories) > 8 or any(changed for _, changed in clipped)


def visible_attributes(item, tokenizer, cap=None):
    source = item.get("attributes", {}); attributes = {}
    for key in ATTRIBUTE_KEYS:
        value = source.get(key)
        if isinstance(value, str) and value.strip(): attributes[key] = value
        elif isinstance(value, list):
            kept = [v for v in value if v.strip()]
            if kept: attributes[key] = kept
    changed = False
    while cap is not None and len(tokenizer.encode(json.dumps(attributes, ensure_ascii=False, separators=(",", ":")), add_special_tokens=False)) > cap:
        changed = True; key = next(reversed(attributes))
        if isinstance(attributes[key], list) and len(attributes[key]) > 1: attributes[key].pop()
        else: del attributes[key]
    return attributes, changed


def pack_row(row, tokenizer, values, max_length=8192, title_max_tokens=64):
    """Gold never affects text or retention; exact native re-tokenization decides fit."""
    from decider.prompt import build, MAX_OPTIONS
    validate_source_row(row, row["domain"], values)
    if title_max_tokens < 1 or max_length < 1:
        raise ValueError("Positive context and history-title limits are required")
    target = row["target"]
    target_categories, target_categories_truncated = visible_categories(target, tokenizer)
    target_attributes, _ = visible_attributes(target, tokenizer)
    visible_target = {k: target[k] for k in ("item_id", "title")}
    visible_target["categories"] = target_categories
    visible_target["attributes"] = target_attributes
    prefix = "Target item: " + json.dumps(visible_target, ensure_ascii=False, separators=(",", ":"))
    prefix += "\nUser's prior interactions (oldest to newest):"
    history = sorted(enumerate(row["history"]), key=lambda pair: (pair[1]["timestamp"], pair[0]))
    lines, title_truncated, category_truncated, attribute_truncated, semantic_available, identifying_available = [], [], [], [], [], []
    for _, item in history:
        title, truncated = clip_text(item["title"], tokenizer, title_max_tokens)
        categories, categories_truncated = visible_categories(item, tokenizer)
        attributes, attributes_truncated = visible_attributes(item, tokenizer, 128)
        visible = {"timestamp": item["timestamp"], "item_id": item["item_id"], "title": title,
                   "categories": categories, "attributes": attributes, "rating": item["rating"]}
        lines.append("\n" + json.dumps(visible, ensure_ascii=False, separators=(",", ":")))
        title_truncated.append(truncated)
        category_truncated.append(categories_truncated)
        attribute_truncated.append(attributes_truncated)
        semantic_available.append(bool(title.strip() or any(v.strip() for v in categories) or attributes))
        identifying_available.append(bool(title.strip() or any(v for key, v in attributes.items() if key != "main_category")))
    question = SimpleNamespace(text=QUESTION, options=[rating_text(v) for v in values], gold=values.index(target["rating"]))

    def native(start):
        return build(SimpleNamespace(context=prefix + "".join(lines[start:]), qs=[question]), tokenizer,
                     rng=common.CanonicalOptions(), max_options=MAX_OPTIONS,
                     max_ctx_tokens=2**31 - 1, layout="state_first", chat=None)

    empty = native(len(lines))
    if len(empty["ids"]) > max_length:
        raise ValueError(f"Target title and complete question/options alone exceed budget: {row['id']}")
    # Independent line token lengths locate the boundary cheaply; final fit is
    # always measured with upstream build's complete-context tokenization.
    lengths = [len(tokenizer.encode(line, add_special_tokens=False)) for line in lines]
    used, start = len(empty["ids"]), len(lines)
    while start and used + lengths[start - 1] <= max_length:
        start -= 1; used += lengths[start]
    item = native(start)
    while len(item["ids"]) > max_length and start < len(lines):
        start += 1; item = native(start)
    while start:
        bigger = native(start - 1)
        if len(bigger["ids"]) > max_length:
            break
        start -= 1; item = bigger
    if start == len(lines):
        raise ValueError(f"No complete historical interaction fits alongside target: {row['id']}")
    if (item["perms"] != [list(range(len(values)))] or item["golds"] != [question.gold]
            or item["nopts"] != [len(values)] or item["slots"] != [len(item["ids"]) - 1]
            or len(item["ids"]) > max_length):
        raise ValueError("Native prompt contract or exact token budget violated")
    meta = {
        "domain": row["domain"], "user_id": row["user_id"],
        "target": {k: target[k] for k in ("timestamp", "item_id", "title")},
        "target_categories_rendered": target_categories, "target_categories_truncated": target_categories_truncated,
        "target_attributes_rendered": target_attributes,
        "target_title_missing": not bool(target["title"].strip()),
        "target_categories_available": any(v.strip() for v in target_categories),
        "target_attributes_available": bool(target_attributes),
        "target_static_semantics_available": bool(target["title"].strip() or any(v.strip() for v in target_categories) or target_attributes),
        "target_identifying_content_available": bool(target["title"].strip() or any(v for key, v in target_attributes.items() if key != "main_category")),
        "source_metadata": row.get("metadata", {}),
        "history_original_count": len(lines), "history_kept_count": len(lines) - start,
        "history_dropped_count": start, "all_history_interactions_kept": start == 0,
        "history_titles_truncated_count": sum(title_truncated),
        "retained_history_titles_truncated_count": sum(title_truncated[start:]),
        "history_categories_truncated_count": sum(category_truncated),
        "retained_history_categories_truncated_count": sum(category_truncated[start:]),
        "history_attributes_truncated_count": sum(attribute_truncated),
        "retained_history_attributes_truncated_count": sum(attribute_truncated[start:]),
        "history_static_semantics_available_count": sum(semantic_available),
        "retained_history_static_semantics_available_count": sum(semantic_available[start:]),
        "history_identifying_content_available_count": sum(identifying_available),
        "retained_history_identifying_content_available_count": sum(identifying_available[start:]),
        "complete_unmodified_history_kept": start == 0 and not any(title_truncated) and not any(category_truncated) and not any(attribute_truncated),
        "earliest_retained_timestamp": history[start][1]["timestamp"],
        "latest_history_timestamp": history[-1][1]["timestamp"],
        "input_ids_sha256": common.json_hash(item["ids"]),
        "n_tokens": len(item["ids"]),
    }
    return item, meta


def quantiles(values):
    return {str(q): float(np.quantile(values, q)) for q in (0, .25, .5, .75, .9, .95, 1)}


def init_pack_worker(tokenizer_path):
    global WORKER_TOKENIZER
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer
    WORKER_TOKENIZER = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)


def pack_worker(job):
    row, values, max_length, title_max_tokens = job
    return pack_row(row, WORKER_TOKENIZER, values, max_length, title_max_tokens)


def packed_source(path, domain, values, tokenizer, args, pool):
    """Bound both queued histories and returned token rows; maintain source order."""
    batch = []
    def consume(items):
        jobs = [(row, values, args.max_length, args.title_max_tokens) for _, row in items]
        packed = pool.map(pack_worker, jobs, chunksize=4) if pool else (
            pack_row(row, tokenizer, values, args.max_length, args.title_max_tokens) for _, row in items)
        for (source_row, row), (native, meta) in zip(items, packed):
            yield source_row, row, native, meta
    with Path(path).open() as handle:
        for source_row, line in enumerate(handle):
            row = json.loads(line); validate_source_row(row, domain, values)
            batch.append((source_row, row))
            if len(batch) >= args.prepare_batch_size:
                yield from consume(batch); batch = []
        if batch: yield from consume(batch)


def prepare(args):
    from transformers import AutoTokenizer
    out = Path(args.out).resolve()
    if out.exists():
        raise FileExistsError("Immutable cache output already exists; do not overwrite a paired input")
    if len(args.data) != len(args.manifest):
        raise ValueError("Provide one --manifest for each --data, in the same order")
    tokenizer_path = Path(args.tokenizer).resolve()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    cfg = json.loads((tokenizer_path / "decider_config.json").read_text())
    if cfg.get("layout", "plain") != "plain" or cfg.get("chat_template") is True:
        raise ValueError("This cache requires the released plain-layout tokenizer")
    tmp = out.with_name(out.name + f".preparing.{os.getpid()}")
    tmp.mkdir(parents=True)
    token_offsets, record_offsets, lengths = [0], [], []
    seen_ids, seen_users = set(), set()
    domains = {}; index = 0
    pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=init_pack_worker, initargs=(str(tokenizer_path),)) if args.workers > 1 else None
    try:
        with (tmp / "tokens.bin").open("wb") as tf, (tmp / "records.jsonl").open("wb") as mf:
            for source_path, manifest_path in zip(args.data, args.manifest):
                source_path, manifest_path = Path(source_path).resolve(), Path(manifest_path).resolve()
                manifest = json.loads(manifest_path.read_text()); domain = manifest.get("domain")
                if not isinstance(domain, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", domain) or domain in domains:
                    raise ValueError("Source manifests must name unique filesystem-safe domains")
                values = rating_scale(manifest)
                marker = manifest_path.parent / "COMPLETE"
                if not marker.exists():
                    raise ValueError(f"Source selection is not COMPLETE: {manifest_path}")
                marker_text = marker.read_text().strip()
                try:
                    marker_info = json.loads(marker_text)
                except json.JSONDecodeError:
                    marker_info = marker_text
                marker_sha = marker_info.get("manifest_sha256") if isinstance(marker_info, dict) else marker_info
                manifest_sha = common.digest(manifest_path)
                if marker_sha != manifest_sha:
                    raise ValueError("Source COMPLETE does not match its current manifest")
                source_sha = common.digest(source_path)
                source_info = manifest.get("files", {}).get(source_path.name)
                if not isinstance(source_info, dict) or source_info.get("sha256") != source_sha:
                    raise ValueError("Source JSONL is not the exact file identified by this manifest")
                declared_counts = [v for v in (source_info.get("rows"), manifest.get("n_records"),
                                               manifest.get("records"), manifest.get("selected_users"))
                                   if v is not None]
                if not declared_counts or any(type(v) is not int or v < 1 for v in declared_counts) or len(set(declared_counts)) != 1:
                    raise ValueError("Source manifest needs consistent positive output record counts")
                expected_records = declared_counts[0]
                labels = Counter(); original, kept, title_cuts, category_cuts, attribute_cuts, unmodified = [], [], [], [], [], []
                semantic_counts = Counter()
                first_index = index
                for source_row, row, native, meta in packed_source(source_path, domain, values, tokenizer, args, pool):
                        identity = (domain, str(row["user_id"]))
                        if row["id"] in seen_ids or identity in seen_users:
                            raise ValueError("Each selected domain/user must have exactly one target")
                        seen_ids.add(row["id"]); seen_users.add(identity)
                        meta.update(source_row_index=source_row)
                        ids = np.asarray(native["ids"])
                        if ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids > 2**32 - 1):
                            raise ValueError("Token IDs must fit uint32")
                        tf.write(ids.astype("<u4").tobytes()); token_offsets.append(token_offsets[-1] + len(ids))
                        lengths.append(len(ids)); record_offsets.append(mf.tell())
                        record = {"index": index, "id": row["id"], "domain": domain, "benchmark": domain,
                                  "subject": "", "user_id": row["user_id"], "answer_index": native["golds"][0],
                                  "rating_values": values, "gold_rating": row["target"]["rating"],
                                  "metadata": meta}
                        mf.write((json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode())
                        labels[record["answer_index"]] += 1; original.append(meta["history_original_count"])
                        kept.append(meta["history_kept_count"]); title_cuts.append(meta["history_titles_truncated_count"])
                        category_cuts.append(meta["history_categories_truncated_count"])
                        attribute_cuts.append(meta["history_attributes_truncated_count"])
                        unmodified.append(meta["complete_unmodified_history_kept"])
                        for key in ("target_title_missing", "target_categories_available", "target_attributes_available", "target_static_semantics_available", "target_identifying_content_available",
                                    "history_static_semantics_available_count", "retained_history_static_semantics_available_count",
                                    "history_identifying_content_available_count", "retained_history_identifying_content_available_count"):
                            semantic_counts[key] += int(meta[key])
                        index += 1
                        if index % 1000 == 0:
                            print(json.dumps({"event": "prepare_progress", "domain": domain, "records": index}), flush=True)
                if not original or len(labels) != len(values) or len(set(labels.values())) != 1:
                    raise ValueError(f"Selected targets must be exactly balanced over actual ratings: {domain}: {labels}")
                if len(original) != expected_records:
                    raise ValueError("Source JSONL row count differs from manifest")
                if common.digest(source_path) != source_sha or common.digest(manifest_path) != manifest_sha:
                    raise ValueError("Source JSONL changed during packing")
                domains[domain] = {
                    "rating_values": values, "n_questions": len(original), "first_index": first_index,
                    "class_counts": [labels[k] for k in range(len(values))],
                    "source": {"path": str(source_path), "sha256": source_sha,
                               "manifest_path": str(manifest_path), "manifest_sha256": common.digest(manifest_path),
                               "manifest": manifest},
                    "packing": {"original_interactions": sum(original), "kept_interactions": sum(kept),
                                "all_history_interactions_kept_questions": sum(a == b for a, b in zip(original, kept)),
                                "all_history_interactions_kept_fraction": sum(a == b for a, b in zip(original, kept)) / len(original),
                                "complete_unmodified_history_fraction": sum(unmodified) / len(original),
                                "original_history_count_quantiles": quantiles(original), "kept_history_count_quantiles": quantiles(kept),
                                "history_title_truncations": sum(title_cuts), "history_category_truncations": sum(category_cuts),
                                "history_attribute_truncations": sum(attribute_cuts)},
                    "static_content_coverage": {**dict(semantic_counts),
                        **{key + "_fraction": semantic_counts[key] / len(original) for key in
                           ("target_title_missing", "target_categories_available", "target_attributes_available", "target_static_semantics_available", "target_identifying_content_available")},
                        "history_static_semantics_available_fraction": semantic_counts["history_static_semantics_available_count"] / sum(original),
                        "retained_history_static_semantics_available_fraction": semantic_counts["retained_history_static_semantics_available_count"] / sum(kept),
                        "history_identifying_content_available_fraction": semantic_counts["history_identifying_content_available_count"] / sum(original),
                        "retained_history_identifying_content_available_fraction": semantic_counts["retained_history_identifying_content_available_count"] / sum(kept),
                        "interpretation": "Broad semantics includes categories/main_category. Identifying content requires title or directors/starring/studio/authors; neither proves completeness or historical versioning."}}
        for name, array in (("token_offsets", np.asarray(token_offsets, dtype=np.uint64)),
                            ("record_offsets", np.asarray(record_offsets, dtype=np.uint64)),
                            ("lengths", np.asarray(lengths, dtype=np.uint32))):
            np.save(tmp / (name + ".npy"), array, allow_pickle=False)
        files = ["tokens.bin", "records.jsonl", "token_offsets.npy", "record_offsets.npy", "lengths.npy"]
        tokenizer_files = [p for p in tokenizer_path.iterdir() if p.name in
                           ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "decider_config.json")]
        manifest = {"schema_version": 1, "protocol": PROTOCOL, "n_questions": index, "n_tokens": token_offsets[-1],
                    "max_length": args.max_length, "history_title_max_tokens": args.title_max_tokens,
                    "preparation_workers": args.workers, "prepare_batch_size": args.prepare_batch_size,
                    "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                    "domains": domains, "tokenizer_path": str(tokenizer_path),
                    "tokenizer_files_sha256": {p.name: common.digest(p) for p in tokenizer_files},
                    "source_sha256": {str(Path(__file__).relative_to(ROOT)): common.digest(__file__),
                                      "vendor/decider/decider/prompt.py": common.digest(ROOT / "vendor/decider/decider/prompt.py")},
                    "files": {name: {"bytes": (tmp / name).stat().st_size, "sha256": common.digest(tmp / name)} for name in files},
                    "created_at": datetime.now().astimezone().isoformat()}
        common.atomic_json(tmp / "manifest.json", manifest)
        common.atomic_json(tmp / "COMPLETE", {"manifest_sha256": common.digest(tmp / "manifest.json"), "n_questions": index})
        os.replace(tmp, out)
        print(json.dumps({"event": "cache_complete", "path": str(out), "n_questions": index,
                          "domains": {d: {"n": v["n_questions"], "packing": v["packing"]} for d, v in domains.items()}}), flush=True)
    except BaseException:
        # Preserve the explicitly incomplete directory for debugging; it is
        # never accepted by evaluation as a completed paired input.
        raise
    finally:
        if pool is not None: pool.shutdown(wait=True, cancel_futures=True)


class RatingCache:
    def __init__(self, directory, *, verify=True):
        self.path = Path(directory).resolve()
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        marker = json.loads((self.path / "COMPLETE").read_text())
        self.manifest_sha256 = common.digest(self.path / "manifest.json")
        if marker["manifest_sha256"] != self.manifest_sha256:
            raise ValueError("Incomplete or changed rating cache manifest")
        if verify:
            for name, info in self.manifest["files"].items():
                path = self.path / name
                if path.stat().st_size != info["bytes"] or common.digest(path) != info["sha256"]:
                    raise ValueError(f"Rating cache artifact integrity mismatch: {name}")
        self.tokens = np.memmap(self.path / "tokens.bin", mode="r", dtype="<u4")
        self.offsets = np.load(self.path / "token_offsets.npy", mmap_mode="r", allow_pickle=False)
        self.lengths = np.load(self.path / "lengths.npy", mmap_mode="r", allow_pickle=False)
        self.record_offsets = np.load(self.path / "record_offsets.npy", mmap_mode="r", allow_pickle=False)
        self.handle = (self.path / "records.jsonl").open("rb")
        if (len(self.offsets) != len(self) + 1 or len(self.lengths) != len(self)
                or len(self.record_offsets) != len(self) or self.offsets[-1] != len(self.tokens)
                or not np.array_equal(np.diff(self.offsets), self.lengths)
                or np.any(self.lengths < 1) or np.any(self.lengths > self.manifest["max_length"])):
            raise ValueError("Corrupt ragged cache offsets or lengths")

    def __len__(self):
        return self.manifest["n_questions"]

    def row(self, index):
        self.handle.seek(int(self.record_offsets[index])); row = json.loads(self.handle.readline())
        if row["index"] != index:
            raise ValueError("Rating cache metadata offset mismatch")
        row["options"] = [rating_text(v) for v in row["rating_values"]]
        return row

    def item(self, index):
        row = self.row(index); ids = self.tokens[int(self.offsets[index]):int(self.offsets[index + 1])].tolist()
        if common.json_hash(ids) != row["metadata"]["input_ids_sha256"]:
            raise ValueError("Per-question native token identity changed")
        return {"ids": ids, "slots": [len(ids) - 1], "golds": [row["answer_index"]],
                "nopts": [len(row["rating_values"])], "task": row["domain"], "ex_id": row["id"]}


def rating_metrics(rows, values):
    k = len(values); matrix = [[0] * k for _ in range(k)]
    if not rows:
        raise ValueError("An empty domain is not a completed rating evaluation")
    for row in rows:
        if row["rating_values"] != values:
            raise ValueError("Mixed rating scales within domain")
        matrix[row["answer_index"]][row["prediction"]] += 1
    per_class = []
    for c, value in enumerate(values):
        support, predicted = sum(matrix[c]), sum(row[c] for row in matrix); tp = matrix[c][c]
        per_class.append({"rating": value, "support": support, "predicted_count": predicted, "tp": tp,
                          "precision": tp / predicted if predicted else 0., "recall": tp / support if support else 0.,
                          "f1": 2 * tp / (support + predicted) if support + predicted else 0.})
    return {"n_questions": len(rows), "rating_values": values, "correct": sum(matrix[c][c] for c in range(k)),
            "accuracy": sum(matrix[c][c] for c in range(k)) / len(rows),
            "macro_f1": math.fsum(x["f1"] for x in per_class) / k,
            "nll": math.fsum(row["nll"] for row in rows) / len(rows),
            "mae": math.fsum(abs(values[row["prediction"]] - values[row["answer_index"]]) for row in rows) / len(rows),
            "per_class": per_class, "confusion_matrix": matrix,
            "uniform_random_expected_accuracy": 1 / k}


def evaluate(args):
    global FAILURE_DIRECTORY
    rank, world, local_rank = (int(os.environ.get(k, d)) for k, d in
                               (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")))
    if not 0 <= rank < world:
        raise ValueError("Invalid rank")
    out = Path(args.out).resolve(); protected = [Path(args.model).resolve(), Path(args.cache).resolve()]
    if args.adapter:
        ap = Path(args.adapter).resolve(); protected.append(ap.parents[1] if ap.parent.name == "checkpoints" else ap)
    if any(out == p or p in out.parents for p in protected):
        raise ValueError("OOD evaluation output must be outside model/cache/training directories")
    out.mkdir(parents=True, exist_ok=True); lock = (out / f".rank{rank}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); FAILURE_DIRECTORY = out
    stop = [False]
    def request_stop(*_): stop[0] = True
    signal.signal(signal.SIGTERM, request_stop); signal.signal(signal.SIGINT, request_stop)
    log_file = (out / f"events.rank{rank}.jsonl").open("a", buffering=1)
    def log(event, **values):
        line = json.dumps({"time": datetime.now().astimezone().isoformat(), "pid": os.getpid(), "rank": rank,
                           "world_size": world, "event": event, **values}, allow_nan=False)
        print(line, flush=True); log_file.write(line + "\n")
    log("preflight_start")
    cache = RatingCache(args.cache); base, adapter = common.model_identity(args.model, args.adapter, args.model_lock)
    for name, expected in cache.manifest["tokenizer_files_sha256"].items():
        if common.digest(Path(args.model) / name) != expected:
            raise ValueError("Cache tokenizer differs from the evaluated base")
    if cache.manifest["protocol"] != PROTOCOL:
        raise ValueError("Cache rating protocol differs from evaluator")
    config = {"schema_version": 1, "base": base, "adapter": adapter, "cache": str(cache.path),
              "cache_manifest_sha256": cache.manifest_sha256, "cache_manifest": cache.manifest,
              "protocol": PROTOCOL, "n_questions": len(cache), "world_size": world,
              "micro_max_rows": args.micro_max_rows, "micro_max_tokens": args.micro_max_tokens,
              "source_sha256": {str(p.relative_to(ROOT)): common.digest(p) for p in
                  (Path(__file__), ROOT / "scripts/evaluate_decider_benchmarks.py", ROOT / "src/decider_usersim/runtime.py",
                   ROOT / "vendor/decider/decider/model.py", ROOT / "vendor/decider/decider/prompt.py")},
              "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft")}}
    fingerprint = common.json_hash(config); config_path = out / "run_config.json"
    if rank == 0:
        if config_path.exists():
            if not args.resume or json.loads(config_path.read_text()) != config:
                raise ValueError("Resume needs identical model, cache, code, protocol and execution configuration")
        elif args.resume:
            raise ValueError("--resume requires existing run_config.json")
        else:
            common.atomic_json(config_path, config)
    common.wait_for(config_path, lambda: stop[0])
    if json.loads(config_path.read_text()) != config:
        raise ValueError("Rank configuration mismatch")
    if (out / "COMPLETE").exists():
        marker = json.loads((out / "COMPLETE").read_text())
        if not args.resume or marker["config_sha256"] != fingerprint:
            raise ValueError("Unexpected completed output")
        for name, expected in marker["files_sha256"].items():
            if common.digest(out / name) != expected:
                raise ValueError("Completed result was modified")
        log("already_complete"); return
    if args.resume:
        for name in (f"FAILED_rank{rank}.json", f"STOPPED_rank{rank}.json"):
            p = out / name
            if p.exists(): p.rename(p.with_name(p.name + f".previous.{time.time_ns()}"))
    import torch
    from decider.model import collate
    from decider_usersim.runtime import microbatches
    if not torch.cuda.is_available():
        raise RuntimeError("Model inference requires CUDA; cache preparation and unit tests are CPU-only")
    torch.cuda.set_device(local_rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native BF16 is required")
    device = torch.device("cuda", local_rank); log("model_loading", adapter=bool(adapter))
    model, info = common.load_model(args.model, args.adapter); model.to(device); model.eval()
    if any(p.requires_grad for p in model.parameters()) or any(m.training for m in model.modules()):
        raise ValueError("Evaluation requires fully frozen eval mode")
    common.atomic_json(out / f"loading_info.rank{rank}.json", info)
    log("model_ready", total_parameters=sum(p.numel() for p in model.parameters()), trainable_parameters=0)
    (out / "shards").mkdir(exist_ok=True); (out / "domains").mkdir(exist_ok=True)
    all_results = []; domain_results = {}; began = time.monotonic()
    for domain, spec in cache.manifest["domains"].items():
        indices = range(spec["first_index"], spec["first_index"] + spec["n_questions"])
        local = {i: cache.row(i) for i in indices if i % world == rank}
        journal = out / "shards" / f"{domain}.rank{rank}.jsonl"
        restored = common.recover_journal(journal, local, args.resume)
        for index, record in restored.items():
            validate_rating_prediction(record, local[index])
        todo = [i for i in local if i not in restored]
        log("domain_start", domain=domain, local_total=len(local), global_total=spec["n_questions"], restored=len(restored))
        def score(group):
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in
                     collate([cache.item(i) for i in group], model.tok.pad_token_id).items()}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch).float()
            logp = torch.log_softmax(logits, dim=-1); result = []
            for offset, index in enumerate(group):
                row = local[index]; values = row["rating_values"]; k = len(values)
                probabilities = logp[offset, :k].exp().cpu().tolist()
                predicted = max(range(k), key=probabilities.__getitem__)
                record = {name: row[name] for name in ("index", "id", "domain", "benchmark", "subject", "user_id",
                                                       "answer_index", "gold_rating", "rating_values", "metadata")}
                record.update(logits=logits[offset, :k].cpu().tolist(), probabilities=probabilities,
                              prediction=predicted, predicted_rating=values[predicted], correct=predicted == row["answer_index"],
                              expected_rating=math.fsum(v * p for v, p in zip(values, probabilities)),
                              nll=-logp[offset, row["answer_index"]].item(), n_tokens=row["metadata"]["n_tokens"],
                              input_ids_sha256=row["metadata"]["input_ids_sha256"])
                validate_rating_prediction(record, row); result.append(record)
            return result
        def oom(size):
            torch.cuda.empty_cache(); log("oom_batch_split", domain=domain, rows=size)
        next_log = len(restored) + args.log_every
        with journal.open("a") as stream:
            for group in microbatches(todo, cache.lengths, args.micro_max_rows, args.micro_max_tokens):
                if stop[0]: raise KeyboardInterrupt("Safe stop between OOD microbatches")
                scored = common.split_on_oom(group, score, oom)
                for record in scored:
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"); restored[record["index"]] = record
                stream.flush(); os.fsync(stream.fileno())
                if len(restored) >= next_log or len(restored) == len(local):
                    log("progress", domain=domain, completed_local=len(restored), expected_local=len(local),
                        expected_global=spec["n_questions"], elapsed_s=time.monotonic() - began,
                        allocated_gib=torch.cuda.memory_allocated() / 2**30, reserved_gib=torch.cuda.memory_reserved() / 2**30)
                    next_log = len(restored) + args.log_every
        if len(restored) != len(local): raise ValueError("Incomplete rank coverage")
        common.atomic_json(journal.with_suffix(".COMPLETE.json"), {"config_sha256": fingerprint,
                           "n_questions": len(restored), "sha256": common.digest(journal)})
        if rank == 0:
            merged = []
            for peer in range(world):
                pp = out / "shards" / f"{domain}.rank{peer}.jsonl"; marker = pp.with_suffix(".COMPLETE.json")
                common.wait_for(marker, lambda: stop[0]); done = json.loads(marker.read_text())
                if done["config_sha256"] != fingerprint or done["sha256"] != common.digest(pp):
                    raise ValueError("Peer shard provenance mismatch")
                expected = {i: cache.row(i) for i in indices if i % world == peer}
                peer_rows = common.recover_journal(pp, expected, True)
                if len(peer_rows) != len(expected) or len(peer_rows) != done["n_questions"]:
                    raise ValueError("Peer question coverage mismatch")
                for i, record in peer_rows.items(): validate_rating_prediction(record, expected[i])
                merged.extend(peer_rows.values())
            merged.sort(key=lambda row: row["index"])
            if [row["index"] for row in merged] != list(indices): raise ValueError("Domain coverage mismatch")
            result = {"domain": domain, "config_sha256": fingerprint, "cache_manifest_sha256": cache.manifest_sha256,
                      "protocol": PROTOCOL, **rating_metrics(merged, spec["rating_values"])}
            pp = out / "domains" / f"{domain}.predictions.jsonl"; mp = out / "domains" / f"{domain}.metrics.json"
            common.write_predictions(pp, merged); common.atomic_json(mp, result)
            common.atomic_json(out / "domains" / f"{domain}.COMPLETE", {"config_sha256": fingerprint,
                               "n_questions": len(merged), "predictions_sha256": common.digest(pp), "metrics_sha256": common.digest(mp)})
            all_results.extend(merged); domain_results[domain] = result
            log("domain_complete", domain=domain, **{k: result[k] for k in ("n_questions", "accuracy", "macro_f1", "mae", "nll")})
        del restored, local
        gc.collect(); torch.cuda.empty_cache()
    if rank == 0:
        all_results.sort(key=lambda row: row["index"])
        if [row["index"] for row in all_results] != list(range(len(cache))): raise ValueError("Suite coverage mismatch")
        # Avoid pooling MAE across domains with potentially different scales.
        result = {"config_sha256": fingerprint, "cache_manifest_sha256": cache.manifest_sha256,
                  "protocol": PROTOCOL, "base": base, "adapter": adapter, "n_questions": len(cache), "domains": domain_results,
                  "overall_accuracy": sum(row["correct"] for row in all_results) / len(cache),
                  "overall_nll": math.fsum(row["nll"] for row in all_results) / len(cache),
                  "cross_domain_mae": "not pooled because domain rating scales can differ",
                  "elapsed_s": time.monotonic() - began, "completed_at": datetime.now().astimezone().isoformat()}
        common.write_predictions(out / "predictions.jsonl", all_results); common.atomic_json(out / "metrics.json", result)
        common.atomic_json(out / "COMPLETE", {"config_sha256": fingerprint, "n_questions": len(cache),
                           "files_sha256": {n: common.digest(out / n) for n in ("predictions.jsonl", "metrics.json")}})
        log("evaluation_complete", n_questions=len(cache), accuracy=result["overall_accuracy"], nll=result["overall_nll"])


def validate_rating_prediction(record, row):
    common.validate_prediction(record, row)
    for key in ("domain", "user_id", "gold_rating", "rating_values"):
        if record.get(key) != row[key]: raise ValueError(f"Rating prediction identity mismatch: {key}")
    values = row["rating_values"]
    if (record.get("predicted_rating") != values[record["prediction"]]
            or record.get("input_ids_sha256") != row["metadata"]["input_ids_sha256"]
            or record.get("n_tokens") != row["metadata"]["n_tokens"]):
        raise ValueError("Rating value or native input identity mismatch")
    expected = math.fsum(v * p for v, p in zip(values, record["probabilities"]))
    if not numeric(record.get("expected_rating")) or abs(record["expected_rating"] - expected) > 1e-6:
        raise ValueError("Expected rating differs from native option probabilities")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__); subs = p.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare", help="CPU-only immutable native token cache")
    prep.add_argument("--data", nargs="+", required=True); prep.add_argument("--manifest", nargs="+", required=True)
    prep.add_argument("--tokenizer", required=True); prep.add_argument("--out", required=True)
    prep.add_argument("--max-length", type=int, default=8192); prep.add_argument("--title-max-tokens", type=int, default=64)
    prep.add_argument("--workers", type=int, default=4, help="CPU tokenizer worker processes; 1 disables multiprocessing")
    prep.add_argument("--prepare-batch-size", type=int, default=128, help="Bounded number of source histories in flight")
    ev = subs.add_parser("evaluate", help="Single/torchrun multi-GPU frozen inference")
    ev.add_argument("--cache", required=True); ev.add_argument("--model", required=True); ev.add_argument("--adapter")
    ev.add_argument("--out", required=True); ev.add_argument("--resume", action="store_true")
    ev.add_argument("--model-lock", default=str(ROOT / "configs/decider_model_lock.json"))
    ev.add_argument("--micro-max-rows", type=int, default=16); ev.add_argument("--micro-max-tokens", type=int, default=131072)
    ev.add_argument("--log-every", type=int, default=200)
    args = p.parse_args(argv)
    for name in ("max_length", "title_max_tokens", "micro_max_rows", "log_every", "workers", "prepare_batch_size"):
        if hasattr(args, name) and getattr(args, name) < 1: p.error(f"--{name.replace('_','-')} must be positive")
    if hasattr(args, "micro_max_tokens") and args.micro_max_tokens < 64: p.error("Microbatch token budget must be at least 64")
    return args


if __name__ == "__main__":
    try:
        args = parse_args(); prepare(args) if args.command == "prepare" else evaluate(args)
    except SystemExit:
        raise
    except BaseException as error:
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush()
        if FAILURE_DIRECTORY is not None:
            try:
                name = "STOPPED" if isinstance(error, KeyboardInterrupt) else "FAILED"
                common.atomic_json(FAILURE_DIRECTORY / f"{name}_rank{os.environ.get('RANK','0')}.json",
                                   {"time": datetime.now().astimezone().isoformat(), "error": repr(error), "traceback": traceback.format_exc()})
            except BaseException: pass
        os._exit(130 if isinstance(error, KeyboardInterrupt) else 1)
