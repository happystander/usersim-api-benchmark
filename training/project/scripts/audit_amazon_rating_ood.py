#!/usr/bin/env python3
"""Independent full-source audit of frozen Amazon2023 OOD target/history data."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def fingerprint(row, item, rating, timestamp):
    text = json.dumps([row, item, float(rating), timestamp], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(text.encode()).digest(), "big")


def audit(data, raw, out, compare_v1=None):
    started = time.monotonic()
    manifest = json.loads((data / "manifest.json").read_text())
    complete = json.loads((data / "COMPLETE").read_text())
    assert complete["manifest_sha256"] == sha(data / "manifest.json")
    assert manifest["files"]["test.jsonl"]["sha256"] == sha(data / "test.jsonl")
    assert manifest["sources"][0]["sha256"] == sha(raw)
    users, ratings, strong, history_total = {}, Counter(), 0, 0
    allowed = {"main_category", "directors", "starring", "studio", "authors"}
    mask = (1 << 256) - 1
    with (data / "test.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            uid, target, history = r["user_id"], r["target"], r["history"]
            assert uid not in users
            assert set(target) == {"item_id", "title", "categories", "attributes", "timestamp", "rating"}
            assert set(target["attributes"]) <= allowed
            assert target["rating"] in manifest["rating_values"]
            assert len(history) == r["metadata"]["history_count"] == len(r["metadata"]["history_source_rows"])
            assert len(set(r["metadata"]["history_source_rows"])) == len(history)
            stamps = [h["timestamp"] for h in history]
            assert all(t < target["timestamp"] for t in stamps)
            assert stamps == sorted(stamps, reverse=True)
            hsum, hxor = 0, 0
            for h, source_row in zip(history, r["metadata"]["history_source_rows"]):
                assert set(h) == set(target) and set(h["attributes"]) <= allowed
                value = fingerprint(source_row, h["item_id"], h["rating"], h["timestamp"])
                hsum = (hsum + value) & mask
                hxor ^= value
            # Count, sum and XOR of SHA256 event fingerprints verify the full
            # history multiset without retaining millions of Python tuples.
            users[uid] = dict(target_row=r["metadata"]["target_source_row"], target=target,
                              expected=(len(history), hsum, hxor), actual=[0, 0, 0], latest=(-1, -1), target_checked=False)
            ratings[str(target["rating"])] += 1
            strong += bool(target["title"] or any(target["attributes"].get(k) for k in ["directors", "starring", "authors"]))
            history_total += len(history)
    assert len(users) == manifest["n_records"] and len(set(ratings.values())) == 1
    assert history_total == manifest["total_history_events"]
    with gzip.open(raw, "rt") as f:
        for i, row in enumerate(csv.DictReader(f)):
            user = users.get(row["user_id"])
            if user is None:
                continue
            timestamp, rating, item = int(row["timestamp"]), float(row["rating"]), row["parent_asin"]
            user["latest"] = max(user["latest"], (timestamp, i))
            target = user["target"]
            if i == user["target_row"]:
                assert (timestamp, rating, item) == (target["timestamp"], target["rating"], target["item_id"])
                user["target_checked"] = True
            if timestamp < target["timestamp"]:
                value = fingerprint(i, item, rating, timestamp)
                user["actual"][0] += 1
                user["actual"][1] = (user["actual"][1] + value) & mask
                user["actual"][2] ^= value
    for user in users.values():
        assert user["target_checked"]
        assert user["latest"] == (user["target"]["timestamp"], user["target_row"])
        assert tuple(user["actual"]) == user["expected"]
    unchanged = None
    if compare_v1:
        with (data / "test.jsonl").open() as a, (compare_v1 / "test.jsonl").open() as b:
            n = 0
            for left, right in itertools.zip_longest(a, b):
                assert left is not None and right is not None
                new, old = json.loads(left), json.loads(right)
                new["target"].pop("attributes")
                for h in new["history"]:
                    h.pop("attributes")
                assert new == old
                n += 1
            assert n == len(users)
        unchanged = True
    result = dict(status="PASS", domain=manifest["domain"], manifest_sha256=sha(data / "manifest.json"),
                  raw_sha256=sha(raw), n_records=len(users), rating_counts=dict(ratings), audited_history_events=history_total,
                  all_targets_are_last_raw_interaction=True, complete_strict_past_history_multisets_match_raw=True,
                  history_audit="per-user count + independent additive/XOR SHA256 fingerprints of all source-row/item/rating/time tuples",
                  v1_identity_labels_history_unchanged_except_attributes=unchanged,
                  target_title_or_director_actor_author_count=strong,
                  target_title_or_director_actor_author_fraction=strong/len(users), elapsed_s=round(time.monotonic()-started, 3))
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare-v1", type=Path)
    a = p.parse_args()
    audit(a.data, a.raw, a.out, a.compare_v1)
