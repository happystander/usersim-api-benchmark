#!/usr/bin/env python3
"""Freeze user-disjoint, balanced MovieLens-32M enriched native Decider caches.

CPU only; no model weights, existing trainer, or existing caches are modified.
Run --scan-only first to audit class capacity and deterministic target selection.
Then --resume builds exact whole-history-row prompts under the total token cap.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import heapq
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor/decider")]
RATING_VALUES = [n / 2 for n in range(1, 11)]
SPLITS = ("train", "validation", "test")
EVENT_DTYPE = np.dtype([("user_id", "<u4"), ("movie_id", "<u4"),
                        ("timestamp", "<i8"), ("label", "u1"), ("source_row", "<u8")])
QUESTION = "Given the user's observed earlier movie ratings and the candidate movie, what rating will this user give the candidate?"
OPTIONS = [f"{value:.1f} stars" for value in RATING_VALUES]
WORKER = {}


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def identity_hash(*values):
    return int.from_bytes(hashlib.sha256("\0".join(map(str, values)).encode()).digest()[:8], "big")


def user_split(user_id, seed):
    bucket = identity_hash(seed, "movielens-user-partition", user_id) % 12
    return "validation" if bucket == 0 else "test" if bucket == 1 else "train"


def normalized_movie(row):
    result = {"movie_id": int(row["movie_id"])}
    for key in ("title", "plot_summary", "director"):
        value = row.get(key)
        result[key] = value if isinstance(value, str) else ""
    for key in ("genres", "stars"):
        value = row.get(key)
        result[key] = [x for x in value if isinstance(x, str)] if isinstance(value, (list, np.ndarray)) else []
    return result


def load_movies(raw):
    import pandas as pd
    import pyarrow.parquet as pq
    movies = {}
    for row in pd.read_csv(raw / "ml-32m/movies.csv").to_dict("records"):
        movie_id = int(row["movieId"])
        if movie_id in movies:
            raise ValueError("Duplicate official movie ID")
        movies[movie_id] = normalized_movie({"movie_id": movie_id, "title": row["title"], "genres": str(row["genres"]).split("|")})
    enriched, seen = set(), set()
    coverage = Counter()
    for batch in pq.ParquetFile(raw / "movies_enriched.parquet").iter_batches(batch_size=4096):
        for source in batch.to_pylist():
            movie = normalized_movie(source)
            key = movie["movie_id"]
            if key in seen:
                raise ValueError(f"Duplicate enriched movie ID: {key}")
            seen.add(key)
            if key not in movies:
                coverage["enriched_ids_absent_from_official_movies"] += 1
                continue
            movies[key] = movie
            if movie["title"].strip():
                enriched.add(key)
            for field in ("title", "genres", "plot_summary", "director", "stars"):
                coverage[f"nonempty_{field}"] += bool(movie[field])
    return movies, enriched, {"official_movies": len(movies), "enriched_rows": len(seen), "enriched_target_movies": len(enriched), **coverage}


def ingest_ratings(raw, out):
    """Store fixed-width rows; verify official user grouping instead of assuming it."""
    import pandas as pd
    marker = out / "INGESTED.json"
    if marker.exists():
        return json.loads(marker.read_text())
    users, offsets, count, previous_user = [], [], 0, None
    rating_counts = np.zeros(10, dtype=np.int64)
    started = time.monotonic()
    with (out / "ratings_source_order.bin").open("wb") as f:
        chunks = pd.read_csv(raw / "ml-32m/ratings.csv", chunksize=250000,
                             dtype={"userId": np.uint32, "movieId": np.uint32, "rating": np.float32, "timestamp": np.int64})
        for chunk in chunks:
            if list(chunk.columns) != ["userId", "movieId", "rating", "timestamp"]:
                raise ValueError("Unexpected official ratings CSV columns")
            uid = chunk.userId.to_numpy()
            rating = chunk.rating.to_numpy()
            if not (np.isfinite(rating).all() and np.isin(rating, RATING_VALUES).all()):
                raise ValueError("MovieLens observed rating scale differs from its declared half-star scale")
            if ((uid == 0).any() or (chunk.movieId.to_numpy() == 0).any() or (chunk.timestamp.to_numpy() <= 0).any()
                    or (uid[1:] < uid[:-1]).any() or previous_user is not None and uid[0] < previous_user):
                raise ValueError("Invalid identity/timestamp or source CSV is not grouped by ascending user")
            starts = (np.flatnonzero(uid[1:] != uid[:-1]) + 1).tolist()
            if previous_user != int(uid[0]):
                starts.insert(0, 0)
            for begin in starts:
                users.append(int(uid[begin])); offsets.append(count + begin)
            events = np.empty(len(chunk), dtype=EVENT_DTYPE)
            events["user_id"] = uid; events["movie_id"] = chunk.movieId.to_numpy()
            events["timestamp"] = chunk.timestamp.to_numpy()
            events["label"] = (rating * 2 - 1).astype(np.uint8)
            events["source_row"] = np.arange(count, count + len(chunk), dtype=np.uint64)
            rating_counts += np.bincount(events["label"], minlength=10)
            f.write(events.tobytes()); count += len(chunk); previous_user = int(uid[-1])
            if count % 2000000 == 0:
                print(dump({"stage": "ingest", "events": count, "seconds": round(time.monotonic() - started, 1)}), flush=True)
    offsets.append(count)
    np.save(out / "user_ids.npy", np.asarray(users, dtype="<u4"))
    np.save(out / "user_offsets.npy", np.asarray(offsets, dtype="<u8"))
    result = {"n_events": count, "n_users": len(users), "rating_values": RATING_VALUES,
              "raw_class_counts": rating_counts.tolist(), "invalid_rows": 0,
              "event_dtype": EVENT_DTYPE.descr, "source_timestamp_unit": "unix_seconds"}
    write_json(marker, result)
    return result


def strict_history_counts(events):
    """For every cutoff, exclude equal timestamps and ALL copies of target movie."""
    ts = events["timestamp"]
    counts = np.searchsorted(ts, ts, side="left")
    ids, frequencies = np.unique(events["movie_id"], return_counts=True)
    for movie_id in ids[frequencies > 1]:
        where = np.flatnonzero(events["movie_id"] == movie_id)
        counts[where] -= np.searchsorted(ts[where], ts[where], side="left")
    return counts


def select_user_candidates(events, eligible, begin, split, seed, quotas, heaps, latest_index):
    """Prefer actual last targets, then first-per-user/rating, then later rounds."""
    uid = int(events["user_id"][0])
    for label in range(10):
        positions = np.flatnonzero(eligible & (events["label"] == label))[::-1]
        bucket = heaps[split][label]
        limit = quotas[split]
        user_key = identity_hash(seed, split, label, uid)
        for rank, pos in enumerate(positions):
            phase = int(pos != latest_index)
            if len(bucket) == limit and phase == 1:
                worst_phase, worst_round = -bucket[0][0], -bucket[0][1]
                if worst_phase == 0 or rank > worst_round:
                    break
            entry = (-phase, -rank, -user_key, -int(events["source_row"][pos]), int(begin + pos))
            if len(bucket) < limit:
                heapq.heappush(bucket, entry)
            elif entry > bucket[0]:
                heapq.heapreplace(bucket, entry)


def scan_and_select(args, movies, enriched, tokenizer, source_info):
    out = args.out
    ingestion = ingest_ratings(args.raw, out)
    source = np.memmap(out / "ratings_source_order.bin", dtype=EVENT_DTYPE, mode="r")
    ids = np.load(out / "user_ids.npy")
    offsets = np.load(out / "user_offsets.npy")
    # Reserve enough room for ten complete compact rows and past-only summaries.
    # Metadata is never clipped to make a target eligible.
    usable = set()
    target_lengths = []
    enriched_order = sorted(enriched)
    for start in range(0, len(enriched_order), 128):
        group = enriched_order[start:start + 128]
        texts = ["Context:\nCandidate movie: " + dump(movies[mid]) for mid in group]
        batches = tokenizer(texts, add_special_tokens=False, return_attention_mask=False, return_token_type_ids=False)["input_ids"]
        for mid, tokens in zip(group, batches):
            target_lengths.append(len(tokens))
            if len(tokens) <= args.max_length - 3000:
                usable.add(mid)
    write_json(out / "movies.json", {str(key): value for key, value in sorted(movies.items())})
    heaps = {split: [[] for _ in range(10)] for split in SPLITS}
    quotas = dict(zip(SPLITS, (args.train_per_class, args.validation_per_class, args.test_per_class)))
    populations = {split: {"users": 0, "last_only_class_counts": [0] * 10,
                          "eligible_target_class_counts": [0] * 10, "distinct_users_by_rating": [0] * 10} for split in SPLITS}
    global_last = np.zeros(10, dtype=np.int64)
    global_eligible_last = np.zeros(10, dtype=np.int64)
    equal_time_rows, repeated_movie_rows = 0, 0
    largest_movie = max(max(movies), int(source["movie_id"].max()))
    allowed = np.zeros(largest_movie + 1, dtype=bool)
    allowed[list(usable)] = True
    sorted_events = np.memmap(out / "events_by_user_time.bin", dtype=EVENT_DTYPE, mode="w+", shape=(len(source),))
    for u, uid_value in enumerate(ids):
        begin, end = int(offsets[u]), int(offsets[u + 1])
        rows = np.array(source[begin:end], copy=True)
        rows = rows[np.lexsort((rows["source_row"], rows["timestamp"]))]
        sorted_events[begin:end] = rows
        counts = strict_history_counts(rows)
        eligible = (counts >= args.min_history) & allowed[rows["movie_id"]]
        split = user_split(int(uid_value), args.seed)
        pop = populations[split]; pop["users"] += 1
        label_counts = np.bincount(rows["label"][eligible], minlength=10)
        pop["eligible_target_class_counts"] = (np.asarray(pop["eligible_target_class_counts"]) + label_counts).tolist()
        pop["distinct_users_by_rating"] = (np.asarray(pop["distinct_users_by_rating"]) + (label_counts > 0)).tolist()
        last_label = int(rows["label"][-1]); global_last[last_label] += 1
        if eligible[-1]:
            global_eligible_last[last_label] += 1; pop["last_only_class_counts"][last_label] += 1
        equal_time_rows += len(rows) - len(np.unique(rows["timestamp"]))
        repeated_movie_rows += len(rows) - len(np.unique(rows["movie_id"]))
        select_user_candidates(rows, eligible, begin, split, args.seed, quotas, heaps, len(rows) - 1)
        if (u + 1) % 10000 == 0:
            print(dump({"stage": "scan_users", "users": u + 1, "total_users": len(ids)}), flush=True)
    sorted_events.flush()
    by_user = {int(uid): (int(offsets[u]), int(offsets[u + 1])) for u, uid in enumerate(ids)}
    selection, split_summaries, split_users = {}, {}, {}
    for split in SPLITS:
        chosen = [entry[-1] for bucket in heaps[split] for entry in bucket]
        order = np.random.default_rng(args.seed + 100 + SPLITS.index(split)).permutation(len(chosen))
        chosen = [chosen[int(i)] for i in order]
        records, user_counts, labels, latest_counts = [], Counter(), Counter(), Counter()
        histories = []
        for index in chosen:
            event = sorted_events[index]
            uid, label = int(event["user_id"]), int(event["label"])
            begin, end = by_user[uid]
            rows = sorted_events[begin:end]
            n_history = int(np.count_nonzero((rows["timestamp"] < event["timestamp"]) & (rows["movie_id"] != event["movie_id"])))
            is_latest = index == end - 1
            records.append({"id": f"movielens32m:{int(event['source_row'])}", "split": split,
                            "user_id": uid, "event_index": index, "source_row": int(event["source_row"]),
                            "movie_id": int(event["movie_id"]), "timestamp": int(event["timestamp"]),
                            "label": label, "rating": RATING_VALUES[label], "user_begin": begin, "user_end": end,
                            "source_history_count": n_history, "is_user_last_event": is_latest})
            user_counts[uid] += 1; labels[label] += 1; latest_counts[label] += is_latest; histories.append(n_history)
        with (out / f"{split}.selection.jsonl").open("w", encoding="utf-8") as f:
            for record in records:
                f.write(dump(record) + "\n")
        selection[split] = records
        split_users[split] = set(user_counts)
        histogram = Counter(user_counts.values())
        split_summaries[split] = {"n_records": len(records), "class_counts": [labels[i] for i in range(10)],
                                 "distinct_users": len(user_counts), "max_targets_per_user": max(user_counts.values(), default=0),
                                 "targets_per_user_quantiles": np.quantile(list(user_counts.values()), [.5, .95, .99]).tolist() if user_counts else [],
                                 "targets_per_user_histogram": dict(sorted(histogram.items())),
                                 "last_only_targets": sum(latest_counts.values()), "last_only_fraction": sum(latest_counts.values()) / max(1, len(records)),
                                 "last_only_class_counts": [latest_counts[i] for i in range(10)],
                                 "source_history_min_median_p95_max": [min(histories), float(np.median(histories)), float(np.quantile(histories, .95)), max(histories)] if histories else []}
    overlaps = {f"{a}/{b}": len(split_users[a] & split_users[b]) for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))}
    assert not any(overlaps.values())
    all_events = [x["source_row"] for rows in selection.values() for x in rows]
    assert len(all_events) == len(set(all_events))
    feasible = all(split_summaries[s]["class_counts"] == [quotas[s]] * 10 for s in SPLITS)
    report = {"source": ingestion, "source_files": source_info, "rating_values": RATING_VALUES,
              "movie_coverage": {"usable_full_metadata_targets": len(usable), "over_budget_or_missing_target_metadata": len(enriched) - len(usable),
                                 "target_metadata_token_max": max(target_lengths, default=0), "target_metadata_token_quantiles": np.quantile(target_lengths, [.5, .95, .99]).tolist()},
              "global_last_event_class_counts": global_last.tolist(), "global_eligible_last_only_class_counts": global_eligible_last.tolist(),
              "source_equal_timestamp_extra_rows": equal_time_rows, "source_repeated_user_movie_rows": repeated_movie_rows,
              "populations_by_split": populations, "selected": split_summaries, "user_intersections": overlaps,
              "duplicate_target_events": 0, "requested_per_class": quotas, "feasible": feasible,
              "protocol": {"minimum_strict_history": args.min_history, "user_split": "SHA256(seed,NUL,movielens-user-partition,NUL,user_id) first 64 bits modulo 12: validation0,test1,train2..11",
                           "target_selection": "actual last event first; deficient classes use earlier cutoff targets, first per user/rating then second round, ordered by fixed SHA256; no model predictions",
                           "history": "timestamp strictly less than target; every occurrence of target movie excluded; official same-domain source history before cutoff",
                           "split_order": "fixed seeded shuffle; trainer must independently reshuffle train each epoch"}}
    write_json(out / "distribution_audit.json", report)
    if not feasible:
        raise ValueError("Split rating capacities cannot meet exact requested quotas; inspect distribution_audit.json")
    write_json(out / "SCANNED.json", {"distribution_sha256": sha(out / "distribution_audit.json"),
                                     "event_file_sha256": sha(out / "events_by_user_time.bin"),
                                     "movies_sha256": sha(out / "movies.json"),
                                     "selection_sha256": {s: sha(out / f"{s}.selection.jsonl") for s in SPLITS}})
    return report


class Canonical:
    def shuffle(self, values):
        pass

    def sample(self, values, count):
        raise ValueError("Option subsampling is forbidden")


def day(timestamp):
    return datetime.fromtimestamp(int(timestamp), timezone.utc).strftime("%Y-%m-%d")


def compact_line(event, movies):
    movie = movies[int(event["movie_id"])]
    return "\n" + dump([day(event["timestamp"]), movie["title"], "|".join(movie["genres"]), RATING_VALUES[int(event["label"])]])


def past_profile(history, movies, target_movie):
    labels = history["label"].astype(np.int64)
    values = (labels + 1) / 2
    genres = defaultdict(list); directors = defaultdict(list)
    target_genres, target_stars = set(target_movie["genres"]), set(target_movie["stars"])
    related = []
    for event, rating in zip(history, values):
        movie = movies[int(event["movie_id"])]
        for genre in movie["genres"]:
            genres[genre].append(float(rating))
        if movie["director"]:
            directors[movie["director"]].append(float(rating))
        similarity = 8 * bool(target_movie["director"] and movie["director"] == target_movie["director"])
        similarity += 4 * len(target_stars.intersection(movie["stars"])) + len(target_genres.intersection(movie["genres"]))
        if similarity:
            related.append((similarity, int(event["timestamp"]), int(event["source_row"]), event, movie))
    def table(mapping, cap):
        return [{"name": name, "count": len(rs), "mean_rating": round(float(np.mean(rs)), 3)}
                for name, rs in sorted(mapping.items(), key=lambda pair: (-len(pair[1]), pair[0]))[:cap]]
    profile = {"observed_ratings": len(history), "rating_values": RATING_VALUES,
               "rating_counts": np.bincount(labels, minlength=10).tolist(),
               "mean_rating": round(float(values.mean()), 3), "recent_20_mean": round(float(values[-20:].mean()), 3),
               "observed_dates": [day(history["timestamp"][0]), day(history["timestamp"][-1])],
               "genre_preferences": table(genres, 10), "director_preferences": table(directors, 5)}
    related.sort(key=lambda row: row[:3], reverse=True)
    return profile, related[:5]


def render_packed(selection, events, movies, tokenizer, max_length=10000, min_history=10, rich_budget=1500):
    from decider.prompt import build
    begin, end = selection["user_begin"], selection["user_end"]
    target = events[selection["event_index"]]
    user_events = events[begin:end]
    history = user_events[(user_events["timestamp"] < target["timestamp"]) & (user_events["movie_id"] != target["movie_id"])]
    if len(history) < min_history:
        raise ValueError("Selected target has insufficient strictly earlier non-target-movie history")
    target_movie = movies[int(target["movie_id"])]
    profile, related = past_profile(history, movies, target_movie)
    notes = []
    for _, _, _, event, movie in related:
        plot_ids = tokenizer.encode(movie["plot_summary"], add_special_tokens=False)
        plot_excerpt = tokenizer.decode(plot_ids[:100], skip_special_tokens=False).rstrip("\ufffd")
        notes.append({"time": day(event["timestamp"]), "title": movie["title"], "genres": movie["genres"],
                      "director": movie["director"], "stars": movie["stars"], "plot_excerpt": plot_excerpt,
                      "observed_rating": RATING_VALUES[int(event["label"])]})
    def richness():
        return "\nPast-only rating profile: " + dump(profile) + "\nRelevant previously rated movies: " + dump(notes)
    rich_text = richness()
    while len(tokenizer.encode(rich_text, add_special_tokens=False)) > rich_budget:
        if notes:
            notes.pop()
        elif profile["director_preferences"]:
            profile["director_preferences"].pop()
        elif profile["genre_preferences"]:
            profile["genre_preferences"].pop()
        else:
            raise ValueError("Minimal past-only statistics exceed their fixed budget")
        rich_text = richness()
    prefix = "Candidate movie: " + dump(target_movie) + rich_text
    prefix += "\nRecent observed ratings (newest first; [UTC date, movie title, genres, rating]):"
    recent = history[::-1]
    lines = [compact_line(event, movies) for event in recent]
    question = SimpleNamespace(text=QUESTION, options=OPTIONS, gold=int(target["label"]))
    def native(n):
        return build(SimpleNamespace(context=prefix + "".join(lines[:n]), qs=[question]), tokenizer,
                     rng=Canonical(), max_options=10, max_ctx_tokens=2**31 - 1, layout="state_first", chat=None)
    empty = native(0)
    line_tokens = tokenizer(lines, add_special_tokens=False, return_attention_mask=False, return_token_type_ids=False)["input_ids"]
    lengths = [len(row) for row in line_tokens]
    original_estimate = len(empty["ids"]) + sum(lengths)
    used, kept = len(empty["ids"]), 0
    for n_tokens in lengths:
        if used + n_tokens > max_length:
            break
        used += n_tokens; kept += 1
    item = native(kept)
    while len(item["ids"]) > max_length and kept:
        kept -= 1; item = native(kept)
    while kept < len(lines):
        larger = native(kept + 1)
        if len(larger["ids"]) > max_length:
            break
        kept += 1; item = larger
    if kept < min_history:
        raise ValueError(f"Fewer than {min_history} whole history rows fit with complete target: {selection['id']}")
    if not (len(item["ids"]) <= max_length and item["slots"] == [len(item["ids"]) - 1]
            and item["golds"] == [int(target["label"])] and item["nopts"] == [10] and item["perms"] == [list(range(10))]):
        raise ValueError("Native canonical 10-option single-slot contract failed")
    prompt = prefix + "".join(lines[:kept])
    meta = {"domain": "movielens", "source": "MovieLens-32M + pinned movies-enriched", "question_key": "rating",
            "question_id": selection["id"] + "/rating", "rating_values": RATING_VALUES,
            "label": int(target["label"]), "original_label": RATING_VALUES[int(target["label"])],
            "user_id": int(target["user_id"]), "target_movie_id": int(target["movie_id"]),
            "target_timestamp": int(target["timestamp"]), "target_source_row": int(target["source_row"]),
            "split": selection["split"], "is_user_last_event": selection["is_user_last_event"],
            "source_history_count": len(history), "history_kept_count": kept, "history_dropped_count": len(history) - kept,
            "context_truncated": kept < len(history), "candidate_preserved": True,
            "full_enriched_target_preserved": True, "rich_history_tokens": len(tokenizer.encode(rich_text, add_special_tokens=False)),
            "full_prompt_tokens": len(item["ids"]), "untruncated_tokens_sum_of_lines_estimate": original_estimate,
            "prompt_state_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "latest_history_timestamp": int(history["timestamp"][-1]), "timestamp_unit": "unix_seconds",
            "history_target_movie_overlap": 0, "history_source_row_ids": [int(x) for x in recent["source_row"][:kept]],
            "qtype": "choice", "isolated": False}
    item.update(task="rating", ex_id=selection["id"] + "/rating", metadata=meta)
    record = {"id": selection["id"], "user_id": int(target["user_id"]), "split": selection["split"],
              "target": {"source_row": int(target["source_row"]), "movie_id": int(target["movie_id"]), "timestamp": int(target["timestamp"]), "rating": RATING_VALUES[int(target["label"])]},
              "history": [[int(e["source_row"]), int(e["movie_id"]), int(e["timestamp"]), RATING_VALUES[int(e["label"])]] for e in history],
              "history_columns": ["source_row", "movie_id", "timestamp", "rating"], "movie_metadata": "movies.json"}
    return item, record, {"id": selection["id"], "state": prompt, "question": QUESTION, "options": OPTIONS}


def worker_init(out, tokenizer_path, max_length, min_history, rich_budget):
    from transformers import AutoTokenizer
    WORKER.update(events=np.memmap(Path(out) / "events_by_user_time.bin", dtype=EVENT_DTYPE, mode="r"),
                  movies={int(k): v for k, v in json.loads((Path(out) / "movies.json").read_text()).items()},
                  tokenizer=AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True),
                  max_length=max_length, min_history=min_history, rich_budget=rich_budget)


def pack_batch(rows):
    return [render_packed(row, **WORKER) for row in rows]


def encoded_batches(rows, args):
    initargs = (str(args.out), str(args.tokenizer), args.max_length, args.min_history, args.rich_history_budget)
    if args.workers == 1:
        worker_init(*initargs)
        for begin in range(0, len(rows), 8):
            yield pack_batch(rows[begin:begin + 8])
        return
    # Bounded submissions prevent queued 10K-token results from exhausting RAM.
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=worker_init, initargs=initargs) as pool:
        pending = deque()
        for begin in range(0, len(rows), 8):
            pending.append(pool.submit(pack_batch, rows[begin:begin + 8]))
            if len(pending) >= args.workers * 2:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def write_split(args, split):
    out = args.out
    with (out / f"{split}.selection.jsonl").open() as selection_file:
        rows = [json.loads(line) for line in selection_file]
    names = {"tokens": f"{split}.tokens.bin", "token_offsets": f"{split}.token_offsets.npy",
             "lengths": f"{split}.lengths.npy", "slots": f"{split}.slots.npy", "golds": f"{split}.golds.npy",
             "nopts": f"{split}.nopts.npy", "metadata": f"{split}.metadata.jsonl", "metadata_offsets": f"{split}.metadata_offsets.npy"}
    marker = out / f"{split}.READY.json"
    if marker.exists():
        info = json.loads(marker.read_text())
        if info.get("encoding_script_sha256") != sha(__file__) or info.get("selection_sha256") != sha(out / f"{split}.selection.jsonl"):
            raise ValueError("Completed split used different encoding code or selection")
        for value in [*info["files"].values(), *info["audit_files"].values()]:
            if sha(out / value["file"]) != value["sha256"]:
                raise ValueError("Previously completed split changed")
        return info
    # Partial artifacts belong to this new, unsealed builder output and can be
    # recreated deterministically; final COMPLETE directories are never touched.
    offsets, lengths, slots, golds, nopts, metadata_offsets = [0], [], [], [], [], []
    hist_original, hist_kept, full = [], [], 0
    with (out / names["tokens"]).open("wb") as tok, (out / names["metadata"]).open("wb") as metadata, \
            (out / f"{split}.records.jsonl").open("w", encoding="utf-8") as records, \
            (out / f"{split}.prompts.jsonl").open("w", encoding="utf-8") as prompts:
        for batch in encoded_batches(rows, args):
            for item, record, prompt in batch:
                ids = np.asarray(item["ids"], dtype="<u4")
                tok.write(ids.tobytes()); offsets.append(offsets[-1] + len(ids)); lengths.append(len(ids))
                slots.append(item["slots"][0]); golds.append(item["golds"][0]); nopts.append(10)
                metadata_offsets.append(metadata.tell())
                metadata.write((dump({key: item[key] for key in ("task", "ex_id", "metadata")}) + "\n").encode())
                records.write(dump(record) + "\n"); prompts.write(dump(prompt) + "\n")
                hist_original.append(item["metadata"]["source_history_count"]); hist_kept.append(item["metadata"]["history_kept_count"])
                full += not item["metadata"]["context_truncated"]
            if len(lengths) % 1000 == 0:
                print(dump({"stage": "encode", "split": split, "rows": len(lengths), "total": len(rows)}), flush=True)
    arrays = {"token_offsets": (offsets, "<u8"), "lengths": (lengths, "<u4"), "slots": (slots, "<u4"),
              "golds": (golds, "<i2"), "nopts": (nopts, "<u2"), "metadata_offsets": (metadata_offsets, "<u8")}
    for key, (values, dtype) in arrays.items():
        np.save(out / names[key], np.asarray(values, dtype=dtype))
    def statistics(values):
        return {"min": min(values), "median": float(np.median(values)), "p95": float(np.quantile(values, .95)), "max": max(values), "mean": float(np.mean(values))}
    counts = np.bincount(golds, minlength=10).tolist()
    if len(rows) != len(lengths) or counts != [len(rows) // 10] * 10:
        raise ValueError("Encoding changed selected cardinality or class balance")
    info = {"source_records": len(rows), "n_records": len(rows), "n_questions": len(rows), "n_tokens": offsets[-1],
            "encoding_script_sha256": sha(__file__), "selection_sha256": sha(out / f"{split}.selection.jsonl"),
            "records_by_task": {"rating": len(rows)}, "records_by_domain": {"movielens": len(rows)},
            "labels": {"rating": {"valid": len(rows), "class_counts": counts}}, "sequence_length": statistics(lengths),
            "context": {"rows_truncated": len(rows) - full, "full_history_rows": full, "full_history_fraction": full / len(rows),
                        "source_history": statistics(hist_original), "retained_history": statistics(hist_kept),
                        "history_events_retained_fraction": sum(hist_kept) / sum(hist_original)},
            "files": {key: {"file": name, "bytes": (out / name).stat().st_size, "sha256": sha(out / name)} for key, name in names.items()},
            "audit_files": {suffix: {"file": f"{split}.{suffix}", "bytes": (out / f"{split}.{suffix}").stat().st_size,
                                     "sha256": sha(out / f"{split}.{suffix}")} for suffix in ("records.jsonl", "prompts.jsonl", "selection.jsonl")}}
    write_json(marker, info)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=ROOT / "data/raw/MovieLens32MEnriched")
    p.add_argument("--out", type=Path, default=ROOT / "data/processed/decider_movielens32m_enriched_balanced100k_10k_v1")
    p.add_argument("--tokenizer", type=Path, default=ROOT / "data/models/decider_2b_v8")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-length", type=int, default=10000)
    p.add_argument("--min-history", type=int, default=10)
    p.add_argument("--rich-history-budget", type=int, default=1500)
    p.add_argument("--train-per-class", type=int, default=10000)
    p.add_argument("--validation-per-class", type=int, default=1000)
    p.add_argument("--test-per-class", type=int, default=1000)
    p.add_argument("--workers", type=int, default=2, choices=[1, 2, 4, 8, 16])
    p.add_argument("--scan-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        p.error("Run this CPU-only builder with CUDA_VISIBLE_DEVICES=''")
    if min(args.min_history, args.train_per_class, args.validation_per_class, args.test_per_class) < 1 or not 200 <= args.rich_history_budget <= 2000:
        p.error("Positive quotas/history and a 200..2000 rich-history token budget are required")
    if not (args.raw / "COMPLETE").exists():
        raise ValueError("Source download/official-checksum validation is not complete")
    os.environ.update(TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from transformers import AutoTokenizer
    from decider.prompt import resolve_layout
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    if tokenizer.pad_token_id is None or resolve_layout(json.loads((args.tokenizer / "decider_config.json").read_text())) != "plain":
        raise ValueError("Expected released Decider plain-layout tokenizer with a padding token")
    source_info = {name: {"path": str((args.raw / name).resolve()), "bytes": (args.raw / name).stat().st_size, "sha256": sha(args.raw / name)}
                   for name in ("ml-32m/ratings.csv", "ml-32m/movies.csv", "movies_enriched.parquet", "download_manifest.json")}
    config = {"version": 1, "seed": args.seed, "max_length": args.max_length, "min_history": args.min_history,
              "rich_history_budget": args.rich_history_budget, "per_class": [args.train_per_class, args.validation_per_class, args.test_per_class],
              "source": source_info, "tokenizer": str(args.tokenizer.resolve()), "rating_values": RATING_VALUES,
              "tokenizer_sha256": {x.name: sha(x) for x in sorted(args.tokenizer.iterdir()) if x.is_file() and ("token" in x.name or x.name in ("vocab.json", "merges.txt", "decider_config.json"))}}
    if (args.out / "COMPLETE").exists():
        raise FileExistsError("Completed datasets are immutable; choose a new output")
    args.out.mkdir(parents=True, exist_ok=True)
    config_path = args.out / "PREPARING.json"
    if config_path.exists():
        if not args.resume or json.loads(config_path.read_text()) != config:
            raise ValueError("Unfinished output requires --resume with identical source/protocol")
    elif any(args.out.iterdir()):
        raise FileExistsError("Unknown nonempty output")
    else:
        write_json(config_path, config)
    if not (args.out / "SCANNED.json").exists():
        movies, enriched, coverage = load_movies(args.raw)
        write_json(args.out / "movie_metadata_audit.json", coverage)
        report = scan_and_select(args, movies, enriched, tokenizer, source_info)
    else:
        marker = json.loads((args.out / "SCANNED.json").read_text())
        if sha(args.out / "distribution_audit.json") != marker["distribution_sha256"] or sha(args.out / "events_by_user_time.bin") != marker["event_file_sha256"] or sha(args.out / "movies.json") != marker["movies_sha256"]:
            raise ValueError("Scanned source artifacts changed")
        for split, digest in marker["selection_sha256"].items():
            if sha(args.out / f"{split}.selection.jsonl") != digest:
                raise ValueError("Frozen selection changed")
        report = json.loads((args.out / "distribution_audit.json").read_text())
    print(dump({"stage": "selection_complete", "selected": report["selected"], "global_last_only": report["global_eligible_last_only_class_counts"]}), flush=True)
    if args.scan_only:
        return
    splits = {split: write_split(args, split) for split in SPLITS}
    manifest = {"dataset": "MovieLens-32M Movies Enriched balanced second-stage user simulation", "version": args.out.name,
                "domain": "movielens", "rating_values": RATING_VALUES, "source": source_info,
                "tokenizer_directory": str(args.tokenizer.resolve()), "tokenizer_class": type(tokenizer).__name__,
                "tokenizer_files_sha256": config["tokenizer_sha256"], "pad_token_id": tokenizer.pad_token_id,
                "max_length": args.max_length, "layout": "plain", "prompt_order": "state_first", "isolated": False,
                "option_order": "canonical ascending 0.5..5.0; no shuffle or subsampling", "augmentation": "none",
                "action_keys": ["rating"], "record_unit": "one cutoff target and one native option-letter answer slot",
                "truncation": "Keep complete enriched target; past-only profile and relevant details <= fixed budget; retain newest complete compact history rows; no partial row truncation",
                "context_order": "full candidate, past-only profile, relevant historical detail, most-recent-first compact history",
                "token_dtype": "little-endian uint32", "token_offset_unit": "tokens", "metadata_offset_unit": "bytes",
                "splits": splits, "selection_audit": report, "minimum_history": args.min_history,
                "raw_record_history_is_complete": True, "rich_history_budget": args.rich_history_budget,
                "execution": {"workers": args.workers, "threads_per_worker": 1, "ordered_bounded_queue": True},
                "forbidden_input_fields": ["target rating", "same-time or future interactions", "target movie anywhere in history", "global movie rating aggregates", "post-cutoff user statistics"],
                "metadata_temporality": "Movie descriptive metadata is a pinned static snapshot, not historically versioned; behavioral statistics use only strict past",
                "auxiliary_files": {name: {"file": name, "sha256": sha(args.out / name), "bytes": (args.out / name).stat().st_size} for name in ("movies.json", "distribution_audit.json", "movie_metadata_audit.json", "SCANNED.json", "user_ids.npy", "user_offsets.npy", "events_by_user_time.bin", "execution_history.jsonl") if (args.out / name).exists()},
                "code_sha256": {str(path.relative_to(ROOT)): sha(path) for path in (Path(__file__), ROOT / "src/decider_usersim/data.py", ROOT / "vendor/decider/decider/prompt.py")}}
    write_json(args.out / "manifest.json", manifest)
    write_json(args.out / "COMPLETE", {"manifest_sha256": sha(args.out / "manifest.json"), "finished_at": datetime.now(timezone.utc).isoformat()})
    print(dump({"stage": "complete", "directory": str(args.out), "counts": {s: splits[s]["n_questions"] for s in SPLITS}}), flush=True)


if __name__ == "__main__":
    main()
