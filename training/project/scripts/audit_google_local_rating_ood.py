#!/usr/bin/env python3
"""Independently compare every exported Google NY target/history to raw CSV."""
import argparse
import collections
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def signature(item, timestamp, rating):
    # A multiset checksum retains duplicates while being independent of source
    # row order; SHA-256 plus exact counts makes missing/extra history detectable.
    rating = int(rating) if float(rating).is_integer() else rating
    s = json.dumps([item, int(timestamp), rating], ensure_ascii=False, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(s.encode()).digest(), "big")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert (args.data / "COMPLETE").read_text().strip() == sha(manifest_path)
    for name, info in manifest["files"].items():
        assert (args.data / name).stat().st_size == info["bytes"]
        assert sha(args.data / name) == info["sha256"]
    for info in manifest["source"].values():
        assert Path(info["path"]).stat().st_size == info["bytes"]
        assert sha(info["path"]) == info["sha256"]
    assert manifest["version"] == "2021" and manifest["scope"] == "New_York"
    places = {}
    with gzip.open(manifest["source"]["places"]["path"], "rt") as f:
        for line in f:
            obj = json.loads(line)
            cats = obj.get("category")
            cats = cats if isinstance(cats, list) else [cats] if isinstance(cats, str) else []
            title = obj.get("name") if isinstance(obj.get("name"), str) else ""
            places.setdefault(obj["gmap_id"], (title, [x for x in cats if isinstance(x, str)]))
    selected = {}
    rating_counts = collections.Counter()
    exported_history_events = 0
    target_nonempty_titles = 0
    history_nonempty_titles = 0
    for line in (args.data / "records.jsonl").open():
        record = json.loads(line)
        user, target = record["user_id"], record["target"]
        assert user not in selected
        assert record["metadata"]["user_id"] == user
        assert record["domain"] == manifest["domain"]
        assert record["metadata"]["timestamp_unit"] == "unix_milliseconds"
        assert record["metadata"]["history_count"] == len(record["history"])
        assert record["history"]
        target_nonempty_titles += bool(target["title"].strip())
        history_nonempty_titles += sum(bool(e["title"].strip()) for e in record["history"])
        checksum = 0
        previous_ts = target["timestamp"]
        for event in [target] + record["history"]:
            assert set(event) == {"item_id", "timestamp", "title", "categories", "rating"}
            expected_info = places.get(event["item_id"], ("", []))
            assert (event["title"], event["categories"]) == expected_info
        for event in record["history"]:
            assert event["timestamp"] < target["timestamp"]
            assert event["timestamp"] <= previous_ts
            previous_ts = event["timestamp"]
            checksum += signature(event["item_id"], event["timestamp"], event["rating"])
        selected[user] = [record["metadata"]["target_source_row"], target["item_id"], target["timestamp"], target["rating"], len(record["history"]), checksum, 0, 0, False, 0]
        rating_counts[str(target["rating"])] += 1
        exported_history_events += len(record["history"])
    del places
    assert len(selected) == manifest["records"]
    assert dict(rating_counts) == manifest["rating_counts"]
    assert len(set(rating_counts.values())) == 1
    raw_counts = collections.Counter()
    source_rows = 0
    with gzip.open(manifest["source"]["reviews"]["path"], "rt", newline="") as f:
        reader = csv.reader(f)
        assert next(reader) == ["business", "user", "rating", "timestamp"]
        for row_id, (item, user, rating_s, timestamp_s) in enumerate(reader):
            source_rows += 1
            raw_counts[rating_s] += 1
            expected = selected.get(user)
            if expected is None:
                continue
            timestamp, rating = int(timestamp_s), float(rating_s)
            if row_id == expected[0]:
                assert (item, timestamp, rating) == tuple(expected[1:4])
                expected[8] = True
            assert timestamp <= expected[2], "Exported target is not the last timestamp"
            if timestamp == expected[2]:
                assert row_id <= expected[0], "Target tie-break differs from highest source row"
                expected[9] += 1
            else:
                expected[6] += 1
                expected[7] += signature(item, timestamp, rating)
            if source_rows % 5000000 == 0:
                print(json.dumps({"source_rows": source_rows, "stage": "raw_audit"}), flush=True)
    assert raw_counts == manifest["reviews"]["raw_rating_value_counts"]
    assert source_rows == manifest["reviews"]["source_rows"]
    for user, expected in selected.items():
        assert expected[8], f"Missing raw target for {user}"
        assert expected[4] == expected[6], f"History count differs for {user}"
        assert expected[5] == expected[7], f"History multiset differs for {user}"
    summary = {"status": "PASS", "created_unix": int(time.time()), "manifest_sha256": sha(manifest_path), "source_rows": source_rows, "official_webpage_review_count": 33459761, "webpage_minus_actual_rating_rows": 33459761 - source_rows, "selected_users_and_targets": len(selected), "full_strict_past_history_events": exported_history_events, "rating_counts": dict(rating_counts), "nonempty_business_name_coverage": {"targets": target_nonempty_titles, "targets_fraction": target_nonempty_titles / len(selected), "history_events": history_nonempty_titles, "history_events_fraction": history_nonempty_titles / exported_history_events, "definition": "Official business name is a nonempty string after stripping whitespace; category and ID do not count"}, "target_source_mismatch": 0, "nonlast_target": 0, "history_missing_or_extra": 0, "history_nonpast": 0, "same_final_timestamp_excluded": sum(v[9] - 1 for v in selected.values()), "all_exported_titles_categories_match_first_official_metadata_row": True, "all_artifact_and_raw_sha256_verified": True, "method": "Independent full raw CSV pass, all selected targets and all strict-past history events via exact counts plus per-user SHA256 multiset sums; all metadata names/categories independently checked"}
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
