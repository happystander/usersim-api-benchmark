#!/usr/bin/env python3
"""Build a NEW CPU-only balanced mixed native cache; never mutate prior data.

100k unique KuaiSAR exposures, 100k MovieLens training targets, all valid unique
MMLU questions from all official splits. Native whole-row visible history >=20.
The disjoint 30/70 phases are stratified by domain, task and answer position.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor/decider"), str(ROOT / "scripts")]
from decider.prompt import build
from decider.systemone import render_question
from decider_usersim.data import NoShuffle, TokenizedQuestions
from kev_usersim.data import KuaiSARSource
import prepare_decider_movielens_stage2 as ml

REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
KUAI = ROOT / "data/processed/kuaisar_temporal_v1"
MOVIE = ROOT / "data/processed/decider_movielens32m_enriched_balanced100k_10k_v1"
WORKER = {}


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for b in iter(lambda: stream.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def text_sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def balanced_quotas(total, classes):
    if total < classes or classes < 1:
        raise ValueError("Not enough samples for every option")
    return [total // classes + int(i < total % classes) for i in range(classes)]


def kuai_task_budgets(total, keys, binary):
    """Every class is a multiple of ten, so 30/70 stays exactly balanced."""
    if total % 20:
        raise ValueError("Exact balanced binary 30/70 requires a total multiple of20")
    average = total // len(keys)
    budgets = {key: (average // (20 if key in binary else 60)) * (20 if key in binary else 60) for key in keys}
    if min(budgets.values()) < 60:
        raise ValueError("Too few examples for exact class/phase balance")
    first = next(key for key in keys if key in binary)
    budgets[first] += total - sum(budgets.values())
    return budgets


def public_row(item, state, question, options, **extra):
    meta = item["metadata"]
    prompt = state + "\n\nQuestion: " + question
    sample_id = item["ex_id"]
    n = int(item["nopts"][0]); gold = int(item["golds"][0])
    if len(options) != n or not 0 <= gold < n:
        raise ValueError("Option/gold mismatch")
    row = {"sample_id": sample_id, "cache_ex_id": sample_id,
           "domain": meta["domain"], "action": item["task"], "correct_index": gold,
           "options": options, "prompt": prompt, "prompt_sha256": text_sha(prompt),
           "options_sha256": text_sha(dumps(options)),
           "student_input_sha256": hashlib.sha256(np.asarray(item["ids"], dtype="<u4").tobytes()).hexdigest(),
           "visible_history_count": meta.get("history_kept_count"), **extra}
    if row["domain"] != "mmlu" and row["visible_history_count"] < WORKER.get("min_history", 20):
        raise ValueError("Insufficient actual visible complete history rows")
    meta.update({k: row[k] for k in ("sample_id", "prompt_sha256", "options_sha256", "student_input_sha256", "visible_history_count")})
    return item, row


def make_native(state, question, options, gold, task, sample_id, meta, tokenizer, max_length):
    item = build(SimpleNamespace(context=state, qs=[SimpleNamespace(text=question, options=options, gold=gold)]),
                 tokenizer, rng=NoShuffle(), max_options=10, max_ctx_tokens=2**31 - 1, layout="state_first", chat=None)
    if (len(item["ids"]) > max_length or item["golds"] != [gold] or item["nopts"] != [len(options)]
            or item["slots"] != [len(item["ids"]) - 1] or item["perms"] != [list(range(len(options)))]):
        raise ValueError("Complete prompt exceeds budget or native option contract failed")
    item.update(task=task, ex_id=sample_id, metadata=meta)
    return item


def pack_kuai(selection):
    index, key = selection
    source, tokenizer = WORKER["kuai"], WORKER["tokenizer"]
    request = source.request("train", int(index))
    spec = request["questions"][key]
    rendered = render_question({k: spec[k] for k in ("type", "instructions", "criteria") if k in spec})
    lines = request["state"].splitlines(); prefix, histories = lines[:5], lines[5:]
    if any(not line.startswith("{") for line in histories):
        raise ValueError("KuaiSAR renderer no longer has complete JSON history rows")
    gold = int(spec["label"]); minimum = WORKER["min_history"]
    def native(n):
        state = "\n".join(prefix + histories[:n])
        meta = {**request["_meta"], "domain": "kuaisar", "label": gold, "question_key": key,
                "history_kept_count": n, "source_history_count": len(histories), "context_truncated": n < len(histories)}
        item = make_native(state, rendered["question"], rendered["options"], gold, key,
                           f"KuaiSAR/train/{meta['event_id']}/question/{key}", meta, tokenizer, WORKER["max_length"])
        return item, state
    lo, hi, best = minimum, len(histories), None
    while lo <= hi:
        mid = (lo + hi) // 2
        try:
            item, state = native(mid)
        except ValueError as error:
            if "exceeds budget" not in str(error):
                raise
            hi = mid - 1
        else:
            best = item, state; lo = mid + 1
    if best is None:
        return None
    item, state = best
    return public_row(item, state, rendered["question"], rendered["options"],
                      source_event_id=int(request["_meta"]["event_id"]), source_index=int(index))


def pack_movie(selection):
    item, _, prompt = ml.render_packed(selection, WORKER["events"], WORKER["movies"], WORKER["tokenizer"],
                                       WORKER["max_length"], WORKER["min_history"], 1500)
    return public_row(item, prompt["state"], prompt["question"], prompt["options"],
                      source_event_id=selection["source_row"], supplemented=True)


def mmlu_reorder(row, target_position):
    """Keep original question/option semantics even for 'A and B'/'all above'."""
    choices = list(row["choices"]); gold = int(row["answer"])
    if len(choices) != 4 or not 0 <= gold < 4 or not 0 <= target_position < 4:
        raise ValueError("Invalid MMLU four-option question")
    original = "\n".join(f"{chr(65 + i)}. {text}" for i, text in enumerate(choices))
    state = ("Answer the original question below. References to option letters or to 'above'/'below' "
             "refer to this original list, whose order is unchanged.\n\n" + row["question"] +
             "\n\nOriginal options:\n" + original)
    # Randomize all distractors too: a simple swap would expose the correct
    # answer as one of just two displaced options whenever the order changes.
    permutation = sorted([i for i in range(4) if i != gold],
                         key=lambda i: text_sha(dumps([row["question"], choices, "distractor", i])))
    permutation.insert(target_position, gold)
    options = [f"Original option {chr(65 + i)}" for i in permutation]
    return state, "Which original option correctly answers the question?", options, permutation


def pack_mmlu(row):
    target = row["balanced_answer_position"]
    state, question, options, permutation = mmlu_reorder(row, target)
    meta = {"domain": "mmlu", "source": "cais/mmlu", "revision": REVISION,
            "source_split": row["source_split"], "source_row_index": row["source_row_index"],
            "label": target, "original_label": row["answer"], "option_permutation": permutation,
            "subject": row.get("subject", ""), "history_kept_count": None,
            "context_truncated": False, "official_mmlu_test_used_in_training": True,
            "duplicate_source_aliases": row["duplicate_source_aliases"]}
    item = make_native(state, question, options, target, "mmlu_answer", "MMLU/" + row["content_sha256"],
                       meta, WORKER["tokenizer"], WORKER["max_length"])
    return public_row(item, state, question, options,
                      source_split=row["source_split"], subject=row.get("subject", ""))


class Writer:
    """Native cache plus aligned public prompt rows; writes only a NEW directory."""
    def __init__(self, directory):
        self.path = Path(directory)
        self.path.mkdir(parents=True, exist_ok=False)
        self.tokens = (self.path / "train.tokens.bin").open("wb")
        self.metadata = (self.path / "train.metadata.jsonl").open("wb")
        self.rows = (self.path / "train_rows.jsonl").open("wb")
        self.arrays = {k: [] for k in ("lengths", "slots", "golds", "nopts", "metadata_offsets", "row_offsets")}
        self.arrays["token_offsets"] = [0]
        self.seen = set(); self.counts = Counter(); self.histories = []

    def add(self, item, row):
        if row["sample_id"] in self.seen:
            raise ValueError("Duplicate training sample_id")
        self.seen.add(row["sample_id"])
        ids = np.asarray(item["ids"], dtype="<u4")
        self.tokens.write(ids.tobytes()); self.arrays["token_offsets"].append(self.arrays["token_offsets"][-1] + len(ids))
        for key, value in (("lengths", len(ids)), ("slots", item["slots"][0]), ("golds", item["golds"][0]),
                           ("nopts", item["nopts"][0]), ("metadata_offsets", self.metadata.tell()), ("row_offsets", self.rows.tell())):
            self.arrays[key].append(value)
        self.metadata.write((dumps({k: item[k] for k in ("task", "ex_id", "metadata")}) + "\n").encode())
        self.rows.write((dumps(row) + "\n").encode())
        self.counts[(row["domain"], row["action"], row["correct_index"])] += 1
        if row["visible_history_count"] is not None:
            self.histories.append(row["visible_history_count"])

    def finish(self, provenance):
        for f in (self.tokens, self.metadata, self.rows):
            f.close()
        for key, values in self.arrays.items():
            dtype = "<i2" if key == "golds" else "<u2" if key == "nopts" else "<u4" if key in ("lengths", "slots") else "<u8"
            name = "train_rows.offsets.npy" if key == "row_offsets" else f"train.{key}.npy"
            np.save(self.path / name, np.asarray(values, dtype=dtype))
        names = {k: f"train.{k}.npy" for k in self.arrays if k != "row_offsets"}
        names.update(tokens="train.tokens.bin", metadata="train.metadata.jsonl")
        files = {k: {"file": n, "sha256": sha(self.path / n), "bytes": (self.path / n).stat().st_size} for k, n in names.items()}
        info = {"n_questions": len(self.seen), "n_records": len(self.seen), "n_tokens": self.arrays["token_offsets"][-1],
                "sequence_length": {"min": min(self.arrays["lengths"]), "max": max(self.arrays["lengths"]),
                                    "mean": float(np.mean(self.arrays["lengths"]))}, "files": files}
        manifest = {"dataset": "KuaiSAR + MovieLens + full official MMLU", "splits": {"train": info},
                    "counts": {"/".join(map(str, k)): v for k, v in sorted(self.counts.items())},
                    "actual_visible_history_min": min(self.histories) if self.histories else None,
                    "rows": {"file": "train_rows.jsonl", "sha256": sha(self.path / "train_rows.jsonl")},
                    "row_offsets_sha256": sha(self.path / "train_rows.offsets.npy"), **provenance}
        write_json(self.path / "manifest.json", manifest)
        write_json(self.path / "COMPLETE", {"manifest_sha256": sha(self.path / "manifest.json")})
        return manifest


def mapped(function, rows, workers):
    if workers == 1:
        yield from map(function, rows)
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
            # map chunks are deliberately small; no GPU, spawn imports or giant token buffers.
            yield from pool.map(function, rows, chunksize=16)


def prepare_kuai(args, component):
    source = KUAI
    manifest = json.loads((source / "manifest.json").read_text())
    if sha(source / "train_targets.npy") != manifest["splits"]["train"]["targets_sha256"]:
        raise ValueError("KuaiSAR immutable source target checksum changed")
    targets = np.load(source / "train_targets.npy", mmap_mode="r")
    labels = np.load(source / "labels.npy", mmap_mode="r")
    valid = np.flatnonzero(targets[:, 2] - targets[:, 1] >= args.min_history)
    events = targets[valid, 0]
    keys = [k for k in manifest["action_keys"] if k not in ("search", "search_item_related")]
    schema = json.loads((source / "schema.json").read_text()); selections = []
    budgets = kuai_task_budgets(args.kuaisar_count, keys, schema["binary"])
    audit = {}; used_events = set()
    for qid, key in enumerate(keys):
        column = labels[events, manifest["action_keys"].index(key)]
        classes = 2 if key in schema["binary"] else 6
        quotas = balanced_quotas(budgets[key], classes); pools = []
        for label, quota in enumerate(quotas):
            pool = valid[column == label]
            # Reserve true unique extra candidates for rare over-budget complete histories.
            count = min(len(pool), quota + max(100, quota // 5))
            chosen = np.random.default_rng(args.seed + 1000 * qid + label).choice(pool, size=count, replace=False)
            chosen = [int(i) for i in chosen if int(targets[i, 0]) not in used_events]
            if len(chosen) < quota:
                raise ValueError("Cannot meet real unique per-option capacity")
            used_events.update(int(targets[i, 0]) for i in chosen)
            selections.extend((i, key) for i in chosen)
            pools.append(len(pool))
        audit[key] = {"source_history20_pool_counts": pools, "quotas": quotas}
    write_json(args.out / "kuaisar_selection_preflight.json", {"actions": audit, "source_eligible_exposures": len(valid)})
    WORKER["kuai"] = KuaiSARSource(source)
    writer = Writer(component); taken = Counter(); rejected = Counter()
    for result in mapped(pack_kuai, selections, args.workers):
        if result is None:
            rejected["fewer_than_min_history_fit"] += 1; continue
        item, row = result; key, label = row["action"], row["correct_index"]
        if taken[(key, label)] < audit[key]["quotas"][label]:
            writer.add(item, row); taken[(key, label)] += 1
            if len(writer.seen) % 5000 == 0:
                print(dumps({"stage": "kuaisar", "rows": len(writer.seen)}), flush=True)
    del WORKER["kuai"]
    if len(writer.seen) != args.kuaisar_count:
        raise ValueError(f"Real complete-history capacity inadequate after encoding: {taken}")
    return writer.finish({"source_manifest_sha256": sha(source / "manifest.json"), "selection": audit,
                          "rejections": dict(rejected), "duplicates": 0, "synthetic_or_repeated_samples": 0,
                          "leakage_policy": "Original temporal train only; original cutoff and target split unchanged. Users may recur across original temporal splits."})


def prepare_movie(args, component):
    source_manifest = json.loads((MOVIE / "manifest.json").read_text())
    completed = json.loads((MOVIE / "COMPLETE").read_text())
    if sha(MOVIE / "manifest.json") != completed["manifest_sha256"]:
        raise ValueError("MovieLens frozen source manifest changed")
    for info in [*source_manifest["splits"]["train"]["files"].values(),
                 *source_manifest["splits"]["train"]["audit_files"].values()]:
        if sha(MOVIE / info["file"]) != info["sha256"]:
            raise ValueError("MovieLens frozen training artifact changed")
    scan = json.loads((MOVIE / "SCANNED.json").read_text())
    if sha(MOVIE / "events_by_user_time.bin") != scan["event_file_sha256"] or sha(MOVIE / "movies.json") != scan["movies_sha256"]:
        raise ValueError("MovieLens frozen canonical events/metadata changed")
    original = TokenizedQuestions(MOVIE, "train")
    if args.movielens_count % 10:
        raise ValueError("MovieLens count must be divisible by ten")
    quota = args.movielens_count // 10
    writer = Writer(component); used, counts = set(), Counter()
    with (MOVIE / "train.metadata.jsonl").open() as metadata, (MOVIE / "train.prompts.jsonl").open() as prompts:
        for i, (a, b) in enumerate(zip(metadata, prompts, strict=True)):
            meta, prompt = json.loads(a)["metadata"], json.loads(b)
            label = meta["label"]
            if meta["history_kept_count"] < args.min_history or meta["full_prompt_tokens"] > args.max_length or counts[label] >= quota:
                continue
            item = original[i]
            writer.add(*public_row(item, prompt["state"], prompt["question"], prompt["options"],
                                   source_event_id=meta["target_source_row"], supplemented=False))
            used.add(meta["target_source_row"]); counts[label] += 1
    reused = len(writer.seen)
    events = np.memmap(MOVIE / "events_by_user_time.bin", dtype=ml.EVENT_DTYPE, mode="r")
    users, offsets = np.load(MOVIE / "user_ids.npy"), np.load(MOVIE / "user_offsets.npy")
    movies = {int(k): v for k, v in json.loads((MOVIE / "movies.json").read_text()).items()}
    import pyarrow.parquet as pq
    enriched = set(map(int, pq.read_table(ROOT / "data/raw/MovieLens32MEnriched/movies_enriched.parquet", columns=["movie_id"])["movie_id"].to_pylist()))
    deficits = [quota - counts[i] for i in range(10)]
    heaps = {"train": [[] for _ in range(10)]}; populations = np.zeros(10, dtype=np.int64)
    # Per-class heap sizes differ; existing selector takes a scalar per call.
    by_user = {}
    for u, uid in enumerate(users):
        if ml.user_split(int(uid), 42) != "train":
            continue
        begin, end = map(int, offsets[u:u + 2]); rows = events[begin:end]
        eligible = ml.strict_history_counts(rows) >= args.min_history
        eligible &= np.isin(rows["movie_id"], list(enriched)) if len(rows) > 10000 else np.array([int(x) in enriched for x in rows["movie_id"]])
        eligible &= np.array([int(x) not in used for x in rows["source_row"]])
        populations += np.bincount(rows["label"][eligible], minlength=10)
        by_user[int(uid)] = (begin, end)
        for label, deficit in enumerate(deficits):
            if deficit:
                mask = eligible & (rows["label"] == label)
                ml.select_user_candidates(rows, mask, begin, "train", args.seed,
                                          {"train": deficit}, heaps, len(rows) - 1)
    selections = []
    for label in range(10):
        if len(heaps["train"][label]) != deficits[label]:
            raise ValueError("MovieLens genuine training pool too small")
        for entry in heaps["train"][label]:
            index = entry[-1]; event = events[index]; begin, end = by_user[int(event["user_id"])]
            selections.append({"id": f"movielens32m:{int(event['source_row'])}", "split": "train",
                               "source_row": int(event["source_row"]), "event_index": index,
                               "user_begin": begin, "user_end": end, "is_user_last_event": index == end - 1})
    write_json(args.out / "movielens_selection_preflight.json", {"reused": reused, "supplement_count": len(selections),
               "deficits_by_class": deficits, "remaining_source_history20_capacity": populations.tolist(),
               "source_user_partition_seed": 42, "source_user_partition_unchanged": True})
    WORKER.update(events=events, movies=movies)
    for item, row in mapped(pack_movie, selections, args.workers):
        writer.add(item, row)
    del WORKER["events"], WORKER["movies"]
    if len(writer.seen) != args.movielens_count:
        raise ValueError("MovieLens count changed")
    return writer.finish({"source_manifest_sha256": sha(MOVIE / "manifest.json"), "reused": reused,
                          "real_supplemented": len(selections), "duplicate_target_events": 0,
                          "user_partition": "Unchanged source seed42; no original validation/test users", "synthetic_or_repeated_samples": 0})


def mmlu_sources(raw):
    import requests
    raw.mkdir(parents=True, exist_ok=True)
    info = json.loads((ROOT / "data/raw/DeciderBenchmarks_v1/mmlu/source_info.json").read_text())
    if info["sha"] != REVISION:
        raise ValueError("Official MMLU revision changed")
    sources = {}
    for split in ("auxiliary_train", "dev", "validation", "test"):
        remote = f"all/{split}-00000-of-00001.parquet"
        sibling = next(x for x in info["siblings"] if x["rfilename"] == remote)
        existing = ROOT / ("data/raw/MMLU/all_auxiliary_train.parquet" if split == "auxiliary_train" else "data/raw/DeciderBenchmarks_v1/mmlu/source.parquet")
        path = existing if split in ("auxiliary_train", "test") else raw / f"{split}.parquet"
        if not path.exists():
            response = requests.get(f"https://huggingface.co/datasets/cais/mmlu/resolve/{REVISION}/{remote}?download=true", timeout=(30, 180))
            response.raise_for_status(); path.write_bytes(response.content)
        digest = sha(path)
        if digest != sibling["lfs"]["sha256"] or path.stat().st_size != sibling["size"]:
            raise ValueError("Official MMLU file checksum mismatch")
        sources[split] = {"path": str(path), "sha256": digest, "remote_path": remote}
    return sources


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def unique_mmlu(rows):
    groups = defaultdict(list); invalid = []
    for row in rows:
        if (not isinstance(row.get("question"), str) or not row["question"].strip()
                or len(row.get("choices", [])) != 4 or not all(isinstance(x, str) and x.strip() for x in row["choices"])
                or type(row.get("answer")) is not int or not 0 <= row["answer"] < 4):
            invalid.append([row["source_split"], row["source_row_index"]]); continue
        key = text_sha(dumps([normalize(row["question"]), sorted(normalize(x) for x in row["choices"])]))
        groups[key].append(row)
    retained, conflicting = [], []
    for key, copies in sorted(groups.items()):
        answers = {normalize(x["choices"][x["answer"]]) for x in copies}
        if len(answers) != 1:
            conflicting.extend([r["source_split"], r["source_row_index"]] for r in copies); continue
        row = dict(copies[0]); row["content_sha256"] = key
        row["duplicate_source_aliases"] = [[r["source_split"], r["source_row_index"]] for r in copies]
        retained.append(row)
    return retained, {"raw_rows": len(rows), "unique_valid_rows": len(retained), "invalid_rows": invalid,
                      "conflicting_rows": conflicting, "duplicate_rows_collapsed": sum(len(x["duplicate_source_aliases"]) - 1 for x in retained)}


def prepare_mmlu(args, component):
    import pyarrow.parquet as pq
    sources = mmlu_sources(args.out / "source_mmlu")
    rows, counts = [], {}
    for split, info in sources.items():
        part = pq.read_table(info["path"]).to_pylist(); counts[split] = len(part)
        rows += [{**r, "source_split": split, "source_row_index": i} for i, r in enumerate(part)]
    rows, audit = unique_mmlu(rows); audit["raw_split_counts"] = counts
    # Content hash order has no label dependence; cyclic final position guarantees <=1 imbalance.
    for i, row in enumerate(rows):
        row["balanced_answer_position"] = i % 4
    write_json(args.out / "mmlu_selection_preflight.json", audit)
    writer = Writer(component)
    for item, row in mapped(pack_mmlu, rows, args.workers):
        writer.add(item, row)
        if len(writer.seen) % 10000 == 0:
            print(dumps({"stage": "mmlu", "rows": len(writer.seen)}), flush=True)
    return writer.finish({"sources": sources, "selection": audit,
                          "official_test_in_training": True, "mmlu_benchmark_independent_for_this_model": False,
                          "option_balance": "Reorder references to original options; original option order/text retained verbatim in context"})


def phase_assignments(rows, seed=42):
    """Round per-stratum quotas with exact rounded 30% total in every domain."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[(row["domain"], row["action"], row["correct_index"])].append(i)
    phases = ["hard"] * len(rows); audit = {}
    for domain in sorted({k[0] for k in groups}):
        strata = sorted(k for k in groups if k[0] == domain)
        target = (sum(len(groups[k]) for k in strata) * 3 + 5) // 10
        quotas = {k: len(groups[k]) * 3 // 10 for k in strata}
        for k in sorted(strata, key=lambda k: (-(len(groups[k]) * 3 % 10), k))[:target - sum(quotas.values())]:
            quotas[k] += 1
        for k in strata:
            ordered = sorted(groups[k], key=lambda i: text_sha(f"{seed}|phase|{rows[i]['sample_id']}"))
            for i in ordered[:quotas[k]]:
                phases[i] = "soft"
            audit["/".join(map(str, k))] = {"all": len(ordered), "soft": quotas[k], "hard": len(ordered) - quotas[k]}
    return phases, audit


def combine(args, components):
    datasets = [TokenizedQuestions(path, "train") for path in components]
    rows, origins = [], []
    for c, path in enumerate(components):
        with (path / "train_rows.jsonl").open() as stream:
            for i, line in enumerate(stream):
                row = json.loads(line)
                # Keep large prompt strings on disk; only offsets/identities determine phase/order.
                rows.append({k: row[k] for k in ("sample_id", "domain", "action", "correct_index")})
                origins.append((c, i))
    phases, audit = phase_assignments(rows, args.seed)
    order = np.random.default_rng(args.seed).permutation(len(rows))
    handles = [(path / "train_rows.jsonl").open("rb") for path in components]
    offsets = [np.load(path / "train_rows.offsets.npy", mmap_mode="r") for path in components]
    final = args.out / "native"; writer = Writer(final)
    teacher = (final / "teacher_inputs.jsonl").open("w", encoding="utf-8")
    for source_index in order:
        c, i = origins[int(source_index)]; handles[c].seek(int(offsets[c][i])); row = json.loads(handles[c].readline())
        row["phase"] = phases[int(source_index)]; item = datasets[c][i]
        item["metadata"]["phase"] = row["phase"]
        writer.add(item, row)
        if row["phase"] == "soft":
            # Explicit allowlist prevents GT/source labels from entering teacher inference.
            teacher.write(dumps({k: row[k] for k in ("sample_id", "domain", "action", "options", "prompt",
                                "prompt_sha256", "options_sha256", "student_input_sha256", "visible_history_count", "phase")}) + "\n")
        if len(writer.seen) % 20000 == 0:
            print(dumps({"stage": "combine", "rows": len(writer.seen), "total": len(rows)}), flush=True)
    for f in handles:
        f.close()
    teacher.close()
    result = writer.finish({"seed": args.seed, "max_length": args.max_length, "min_visible_history": args.min_history,
                           "phase_counts": dict(Counter(phases)), "phase_class_counts": audit,
                           "phases_disjoint_by_sample_id": True, "mmlu_duplicate_content_collapsed_before_phase_split": True,
                           "source_component_manifests": {str(p): sha(p / "manifest.json") for p in components},
                           "teacher_inputs": {"file": "teacher_inputs.jsonl", "sha256": sha(final / "teacher_inputs.jsonl"), "contains_gt": False},
                           "builder_sha256": sha(__file__), "initial_model": "original un-RL decider_2b_v8",
                           "official_mmlu_test_used_in_training": True,
                           "mmlu_benchmark_independent_for_this_model": False,
                           "ood_dataset_unchanged": "Existing hist50 Amazon Movies/Books and Google Local remain held out"})
    write_json(args.out / "COMPLETE", {"native": str(final), "native_manifest_sha256": sha(final / "manifest.json")})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/decider_mixed_kuaisar100k_movielens100k_mmluall_hist20_v1")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "data/models/decider_2b_v8")
    parser.add_argument("--kuaisar-count", type=int, default=100000)
    parser.add_argument("--movielens-count", type=int, default=100000)
    parser.add_argument("--min-history", type=int, default=20)
    parser.add_argument("--max-length", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.min_history < 20:
        parser.error("This experiment requires at least20 actual visible interactions")
    if (args.out / "COMPLETE").exists() or (args.out.exists() and not args.resume):
        raise FileExistsError("New outputs only; use --resume only for an incomplete preparation")
    args.out.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "resume"}
    if (args.out / "PREPARING.json").exists():
        old = json.loads((args.out / "PREPARING.json").read_text())
        if old["arguments"] != config or old["builder_sha256"] != sha(__file__):
            raise ValueError("Resume code/config changed; use a new output directory")
    else:
        write_json(args.out / "PREPARING.json", {"arguments": config, "builder_sha256": sha(__file__),
                   "started_at": datetime.now(timezone.utc).isoformat()})
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer
    WORKER.update(tokenizer=AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True),
                  max_length=args.max_length, min_history=args.min_history)
    components = []
    for name, prepare in (("kuaisar", prepare_kuai), ("movielens", prepare_movie), ("mmlu", prepare_mmlu)):
        directory = args.out / (name + "_component")
        if directory.exists():
            if not (directory / "COMPLETE").exists():
                raise ValueError(f"Partial component requires explicit inspection before removal: {directory}")
            complete = json.loads((directory / "COMPLETE").read_text())
            if sha(directory / "manifest.json") != complete["manifest_sha256"]:
                raise ValueError("Completed component checksum changed")
        else:
            prepare(args, directory)
        components.append(directory)
    result = combine(args, components)
    print(dumps({"status": "COMPLETE", "native": str(args.out / "native"), "phase_counts": result["phase_counts"]}), flush=True)


if __name__ == "__main__":
    main()
