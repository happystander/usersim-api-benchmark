#!/usr/bin/env python3
"""Independently audit a completed MovieLens cache split using only CPU reads."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor/decider")]
DTYPE = np.dtype([("user_id", "<u4"), ("movie_id", "<u4"),
                  ("timestamp", "<i8"), ("label", "u1"), ("source_row", "<u8")])
VALUES = [index / 2 for index in range(1, 11)]
QUESTION = "Given the user's observed earlier movie ratings and the candidate movie, what rating will this user give the candidate?"
OPTIONS = [f"{value:.1f} stars" for value in VALUES]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def day(timestamp):
    return datetime.fromtimestamp(int(timestamp), timezone.utc).strftime("%Y-%m-%d")


class Canonical:
    def shuffle(self, values):
        pass

    def sample(self, values, count):
        raise AssertionError("Option subsampling must not occur")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("train", "validation", "test"))
    parser.add_argument("--cache", type=Path, default=ROOT / "data/processed/decider_movielens32m_enriched_balanced100k_10k_v1")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Independent audit requires CUDA_VISIBLE_DEVICES=''")
    from transformers import AutoTokenizer
    from decider.prompt import build

    started = time.monotonic()
    directory, split = args.cache.resolve(), args.split
    ready_path = directory / f"{split}.READY.json"
    ready = json.loads(ready_path.read_text())
    ready_sha = sha(ready_path)
    expected_n = 100000 if split == "train" else 10000
    assert ready["n_questions"] == expected_n
    hashes = {}
    for entry in list(ready["files"].values()) + list(ready["audit_files"].values()):
        path = directory / entry["file"]
        assert path.stat().st_size == entry["bytes"]
        hashes[entry["file"]] = sha(path)
        assert hashes[entry["file"]] == entry["sha256"], entry["file"]

    selections = [json.loads(line) for line in (directory / f"{split}.selection.jsonl").open()]
    source = np.memmap(directory / "ratings_source_order.bin", dtype=DTYPE, mode="r")
    events = np.memmap(directory / "events_by_user_time.bin", dtype=DTYPE, mode="r")
    movies = {int(key): value for key, value in json.loads((directory / "movies.json").read_text()).items()}
    assert all(set(movie) == {"movie_id", "title", "plot_summary", "director", "genres", "stars"} for movie in movies.values())
    assert all(movie["movie_id"] == key for key, movie in movies.items())
    arrays = {key: np.load(directory / entry["file"], mmap_mode="r") for key, entry in ready["files"].items()
              if key not in ("tokens", "metadata")}
    tokens = np.memmap(directory / ready["files"]["tokens"]["file"], dtype="<u4", mode="r")
    assert len(selections) == expected_n
    assert all(len(arrays[key]) == expected_n for key in ("lengths", "golds", "nopts", "slots", "metadata_offsets"))
    assert len(arrays["token_offsets"]) == expected_n + 1
    assert arrays["token_offsets"][0] == 0 and arrays["token_offsets"][-1] == len(tokens)
    assert np.array_equal(np.diff(arrays["token_offsets"]), arrays["lengths"])
    assert np.all((arrays["lengths"] > 0) & (arrays["lengths"] <= 10000))
    assert np.all(arrays["nopts"] == 10) and np.all(arrays["slots"] == arrays["lengths"] - 1)
    assert np.bincount(arrays["golds"], minlength=10).tolist() == [expected_n // 10] * 10
    assert np.array_equal(arrays["golds"], [row["label"] for row in selections])
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "data/models/decider_2b_v8", local_files_only=True)
    for begin in range(0, len(tokens), 8_000_000):
        assert int(tokens[begin:begin + 8_000_000].max()) < len(tokenizer)
    question = SimpleNamespace(text=QUESTION, options=OPTIONS, gold=0)
    suffix = tokenizer.encode("\n\nQuestion: " + QUESTION + "\nOptions:" + "".join(
        f"\n({chr(65 + index)}) {value}" for index, value in enumerate(OPTIONS)) + "\nAnswer: (", add_special_tokens=False)
    sample = set(np.random.default_rng(617 + len(split)).choice(expected_n, min(160, expected_n), replace=False).tolist())
    sample.update(np.argsort(arrays["lengths"])[:10].tolist())
    sample.update(np.argsort(arrays["lengths"])[-10:].tolist())
    sample.update(int(np.flatnonzero(arrays["golds"] == label)[0]) for label in range(10))
    decoder = json.JSONDecoder()
    rows_checked = history_events = compact_events = native_checked = 0

    @lru_cache(maxsize=None)
    def excerpt(movie_id):
        encoded = tokenizer.encode(movies[movie_id]["plot_summary"], add_special_tokens=False)
        return tokenizer.decode(encoded[:100], skip_special_tokens=False).rstrip("\ufffd")

    records_path, prompts_path = directory / f"{split}.records.jsonl", directory / f"{split}.prompts.jsonl"
    with records_path.open() as records, prompts_path.open() as prompts, (directory / ready["files"]["metadata"]["file"]).open("rb") as metadata:
        for index, selection in enumerate(selections):
            assert metadata.tell() == int(arrays["metadata_offsets"][index])
            cached_meta, record, prompt = json.loads(metadata.readline()), json.loads(records.readline()), json.loads(prompts.readline())
            meta = cached_meta["metadata"]
            target = source[selection["source_row"]]
            user_rows = events[selection["user_begin"]:selection["user_end"]]
            history = user_rows[(user_rows["timestamp"] < target["timestamp"]) & (user_rows["movie_id"] != target["movie_id"])]
            expected_history = np.column_stack((history["source_row"], history["movie_id"], history["timestamp"], (history["label"].astype(int) + 1) / 2))
            assert len(history) >= 10 and np.array_equal(np.asarray(record["history"]), expected_history)
            assert record["id"] == prompt["id"] == selection["id"] and record["user_id"] == selection["user_id"]
            assert record["split"] == meta["split"] == split
            assert record["target"] == {"source_row": selection["source_row"], "movie_id": selection["movie_id"], "timestamp": selection["timestamp"], "rating": selection["rating"]}
            assert cached_meta["task"] == "rating" and cached_meta["ex_id"] == selection["id"] + "/rating"
            assert meta["label"] == selection["label"] and meta["original_label"] == selection["rating"]
            assert meta["user_id"] == selection["user_id"] and meta["target_source_row"] == selection["source_row"]
            assert meta["target_movie_id"] == selection["movie_id"] and meta["target_timestamp"] == selection["timestamp"]
            assert meta["source_history_count"] == len(history) and meta["latest_history_timestamp"] == int(history["timestamp"][-1])
            assert prompt["question"] == QUESTION and prompt["options"] == OPTIONS
            text = prompt["state"]
            assert sha_bytes(text.encode()) == meta["prompt_state_sha256"]
            assert text.startswith("Candidate movie: ")
            candidate, end = decoder.raw_decode(text[len("Candidate movie: "):])
            assert candidate == movies[selection["movie_id"]]
            rest = text[len("Candidate movie: ") + end:]
            prefix = "\nPast-only rating profile: "
            assert rest.startswith(prefix)
            profile, end = decoder.raw_decode(rest[len(prefix):])
            assert set(profile) == {"observed_ratings", "rating_values", "rating_counts", "mean_rating", "recent_20_mean", "observed_dates", "genre_preferences", "director_preferences"}
            rest = rest[len(prefix) + end:]
            prefix = "\nRelevant previously rated movies: "
            assert rest.startswith(prefix)
            notes, end = decoder.raw_decode(rest[len(prefix):])
            rest = rest[len(prefix) + end:]
            prefix = "\nRecent observed ratings (newest first; [UTC date, movie title, genres, rating]):"
            assert rest.startswith(prefix)
            actual_lines = [json.loads(line) for line in rest[len(prefix):].splitlines() if line]
            kept = meta["history_kept_count"]
            assert len(actual_lines) == kept >= 10 and meta["history_dropped_count"] == len(history) - kept
            assert meta["context_truncated"] == (kept < len(history))
            recent = history[::-1][:kept]
            assert meta["history_source_row_ids"] == recent["source_row"].tolist()
            assert actual_lines == [[day(event["timestamp"]), movies[int(event["movie_id"])]["title"], "|".join(movies[int(event["movie_id"])]["genres"]), VALUES[int(event["label"])]] for event in recent]

            ratings = (history["label"].astype(int) + 1) / 2
            assert profile["observed_ratings"] == len(history) and profile["rating_values"] == VALUES
            assert profile["rating_counts"] == np.bincount(history["label"], minlength=10).tolist()
            assert profile["mean_rating"] == round(float(ratings.mean()), 3)
            assert profile["recent_20_mean"] == round(float(ratings[-20:].mean()), 3)
            assert profile["observed_dates"] == [day(history["timestamp"][0]), day(history["timestamp"][-1])]
            genres, directors, related = defaultdict(list), defaultdict(list), []
            for event, rating in zip(history, ratings):
                movie = movies[int(event["movie_id"])]
                for genre in movie["genres"]:
                    genres[genre].append(float(rating))
                if movie["director"]:
                    directors[movie["director"]].append(float(rating))
                score = 8 * bool(candidate["director"] and candidate["director"] == movie["director"])
                score += 4 * len(set(candidate["stars"]) & set(movie["stars"])) + len(set(candidate["genres"]) & set(movie["genres"]))
                if score:
                    related.append((score, int(event["timestamp"]), int(event["source_row"]), int(event["movie_id"]), float(rating)))
            for field, mapping, cap in (("genre_preferences", genres, 10), ("director_preferences", directors, 5)):
                expected = [{"name": name, "count": len(values), "mean_rating": round(float(np.mean(values)), 3)}
                            for name, values in sorted(mapping.items(), key=lambda item: (-len(item[1]), item[0]))[:cap]]
                assert profile[field] == expected[:len(profile[field])]
            assert len(notes) <= 5
            related.sort(reverse=True)
            for note, (_, timestamp, _, movie_id, rating) in zip(notes, related):
                movie = movies[movie_id]
                assert note == {"time": day(timestamp), "title": movie["title"], "genres": movie["genres"], "director": movie["director"], "stars": movie["stars"], "plot_excerpt": excerpt(movie_id), "observed_rating": rating}
            assert len(notes) <= len(related)
            token_begin, token_end = map(int, arrays["token_offsets"][index:index + 2])
            cached_ids = tokens[token_begin:token_end]
            assert np.array_equal(cached_ids[-len(suffix):], suffix)
            assert meta["full_prompt_tokens"] == len(cached_ids)
            if index in sample:
                question.gold = selection["label"]
                native = build(SimpleNamespace(context=text, qs=[question]), tokenizer, rng=Canonical(), max_options=10, max_ctx_tokens=2**31 - 1, layout="state_first", chat=None)
                assert np.array_equal(cached_ids, native["ids"])
                assert native["golds"] == [selection["label"]] and native["slots"] == [len(cached_ids) - 1]
                assert native["nopts"] == [10] and native["perms"] == [list(range(10))]
                question.gold = (selection["label"] + 5) % 10
                changed = build(SimpleNamespace(context=text, qs=[question]), tokenizer, rng=Canonical(), max_options=10, max_ctx_tokens=2**31 - 1, layout="state_first", chat=None)
                assert changed["ids"] == native["ids"]
                native_checked += 1
            rows_checked += 1
            history_events += len(history)
            compact_events += kept
            if rows_checked % 10000 == 0:
                print(json.dumps({"split": split, "rows_checked": rows_checked, "elapsed_seconds": round(time.monotonic() - started, 1)}), flush=True)
        assert not records.readline() and not prompts.readline() and not metadata.readline()
    assert sha(ready_path) == ready_sha
    report = {"status": "PASS", "split": split, "rows_checked": rows_checked, "full_history_events_checked": history_events,
              "compact_history_events_checked": compact_events, "native_reencoded_rows": native_checked,
              "native_gold_perturbation_invariant": True, "all_cache_indices_and_labels_checked": True,
              "all_native_question_option_answer_suffixes_checked": True, "all_rendered_candidate_profile_notes_and_history_checked": True,
              "exact_class_counts": np.bincount(arrays["golds"], minlength=10).tolist(), "input_length_max": int(arrays["lengths"].max()),
              "file_sha256": hashes, "ready_sha256": ready_sha, "audit_script_sha256": sha(Path(__file__)),
              "elapsed_seconds": round(time.monotonic() - started, 3), "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"]}
    output = ROOT / f"results/decider_movielens_stage2_{split}_independent_audit.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


if __name__ == "__main__":
    main()
