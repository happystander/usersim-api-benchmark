#!/usr/bin/env python3
"""Build a fixed class-balanced last-rating evaluation set (CPU only).

Google Local 2018 full or an explicitly named 2021 region is supported. Sources
are never downloaded here. All strictly earlier interactions remain in JSONL;
the evaluator, not this builder, applies its declared token budget.
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import functools
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import sqlite3
import time

from rating_ood_common import proportional_quotas, selection_hash, stratum_key


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_objects(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        if ".csv" in Path(path).name:
            reader = csv.DictReader(f)
            if reader.fieldnames != ["business", "user", "rating", "timestamp"]:
                raise ValueError(f"Unexpected ratings CSV fields: {reader.fieldnames}")
            for row_id, row in enumerate(reader):
                yield row_id, {"gmap_id": row["business"], "user_id": row["user"], "rating": row["rating"], "time": row["timestamp"]}
            return
        for row_id, line in enumerate(f):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                obj = ast.literal_eval(line)
            if not isinstance(obj, dict):
                raise ValueError(f"Non-object at {path}:{row_id + 1}")
            yield row_id, obj


def categories(value):
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [x for x in value if isinstance(x, str)]
    return []


def interaction(row_id, obj, version):
    """Return a whitelisted DB row; review text/name/response never survive."""
    if version == "2018":
        uid, item, timestamp = obj.get("gPlusUserId"), obj.get("gPlusPlaceId"), obj.get("unixReviewTime")
        unit_multiplier = 1000
    elif version == "2021":
        uid, item, timestamp = obj.get("user_id"), obj.get("gmap_id"), obj.get("time")
        unit_multiplier = 1
    else:
        raise ValueError(version)
    if not isinstance(uid, str) or not uid or not isinstance(item, str) or not item:
        return None, "missing_user_or_item"
    try:
        rating, stamp = float(obj.get("rating")), float(timestamp)
    except (ValueError, TypeError):
        return None, "invalid_rating_or_timestamp"
    if not math.isfinite(rating):
        return None, "nonfinite_rating"
    if not math.isfinite(stamp) or stamp <= 0 or stamp != int(stamp):
        return None, "invalid_timestamp"
    rating = int(rating) if rating.is_integer() else rating
    return (row_id, uid, item, int(stamp) * unit_multiplier, rating, encoded(categories(obj.get("categories", obj.get("category"))))), None


def safe_place(obj, version):
    item_id = obj.get("gPlusPlaceId" if version == "2018" else "gmap_id")
    if not isinstance(item_id, str) or not item_id:
        return None
    # Excludes average rating, review counts, responses, status, related results,
    # addresses, reviewers' names and all user profile information.
    return item_id, {"title": obj.get("name") if isinstance(obj.get("name"), str) else "", "categories": categories(obj.get("category", obj.get("categories")))}


def latest_summary(rows):
    """Rows must be sorted by timestamp then source-row ascending."""
    total = tied = 0
    stamp = None
    last = None
    for row in rows:
        total += 1
        tied = tied + 1 if row[3] == stamp else 1
        stamp = row[3]
        last = row
    if last is None or total == tied:
        return None
    return last, total - tied, tied - 1


def build_record(rows, get_place, *, version, scope, domain):
    """Rows are most recent first; only the first final-timestamp row is GT."""
    target_row = rows[0]
    row_id, user_id, item_id, stamp, gold, _ = target_row

    def event(row, historical):
        rid, _, item, ts, rating, cats = row
        info = get_place(item)
        obj = {"item_id": item, "timestamp": ts, "title": info.get("title", ""), "categories": info.get("categories") or json.loads(cats)}
        obj["rating"] = int(rating) if float(rating).is_integer() else rating
        return obj

    history = [event(row, True) for row in rows[1:] if row[3] < stamp]
    if not history or any(x["timestamp"] >= stamp for x in history):
        raise ValueError("Empty or non-past history")
    return {
        "id": f"{domain}:{user_id}:{row_id}",
        "domain": domain,
        "user_id": user_id,
        "target": event(target_row, False),
        "history": history,
        "metadata": {
            "user_id": user_id, "target_item_id": item_id,
            "target_timestamp": stamp, "target_source_row": row_id,
            "history_count": len(history), "history_order": "recent_first",
            "same_final_timestamp_other_rows_excluded": sum(r[3] == stamp for r in rows) - 1,
            "timestamp_unit": "unix_milliseconds", "split": "test",
            "source": f"Google Local {version}", "scope": scope,
        },
    }


def stage_done(db, key):
    value = db.execute("SELECT value FROM build_meta WHERE key=?", (key,)).fetchone()
    return json.loads(value[0]) if value else None


def set_stage(db, key, value):
    db.execute("INSERT OR REPLACE INTO build_meta VALUES (?, ?)", (key, encoded(value)))
    db.commit()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reviews", type=Path, required=True)
    p.add_argument("--places", type=Path, required=True)
    p.add_argument("--version", choices=["2018", "2021"], required=True)
    p.add_argument("--scope", required=True, help="full for 2018; exact region name for 2021")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--scan-only", action="store_true", help="Scan all rating values and final-rating capacities without selecting")
    p.add_argument("--per-rating", type=int, help="Explicitly authorized equal class size; default is 20%% of eligible users rounded down to a multiple of K")
    args = p.parse_args()
    if args.version == "2018" and args.scope != "full":
        p.error("2018 source is the full release; use --scope full")
    if args.version == "2021" and args.scope.lower() in ("full", "all", "google"):
        p.error("2021 single-file inputs must declare the exact region")
    domain = "google_local_" + args.version + "_" + args.scope.lower().replace(" ", "_")
    source = {k: {"path": str(v.resolve()), "bytes": v.stat().st_size, "sha256": sha256(v)} for k, v in (("reviews", args.reviews), ("places", args.places))}
    config = {"protocol_version": 2, "source": source, "version": args.version, "scope": args.scope, "domain": domain, "seed": args.seed, "selection_fraction": "1/5", "sampling": "equal actual rating options"}
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "build_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Existing output belongs to different sources or protocol")
        if (args.output / "COMPLETE").exists():
            raise FileExistsError("Immutable completed output already exists")
        if not args.resume:
            raise FileExistsError("Use --resume for this unfinished output")
    elif any(args.output.iterdir()):
        raise FileExistsError("Refusing an unknown non-empty output")
    else:
        config_path.write_text(encoded(config) + "\n")
    db = sqlite3.connect(args.output / "build.sqlite3")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("PRAGMA cache_size=-65536")
    db.execute("CREATE TABLE IF NOT EXISTS build_meta (key TEXT PRIMARY KEY,value TEXT)")
    if not stage_done(db, "reviews"):
        db.execute("DROP TABLE IF EXISTS reviews")
        db.execute("CREATE TABLE reviews(row_id INTEGER PRIMARY KEY,user_id TEXT,item_id TEXT,timestamp INTEGER,rating NUMERIC,categories TEXT)")
        batch, skipped = [], collections.Counter()
        raw_values, valid_values = collections.Counter(), collections.Counter()
        read_count = valid = 0
        for row_id, obj in read_objects(args.reviews):
            row, error = interaction(row_id, obj, args.version)
            read_count += 1
            raw_values[str(obj.get("rating"))] += 1
            if error:
                skipped[error] += 1
            else:
                batch.append(row)
                valid += 1
                valid_values[str(row[4])] += 1
            if len(batch) >= 20000:
                db.executemany("INSERT INTO reviews VALUES (?,?,?,?,?,?)", batch)
                db.commit()
                batch.clear()
            if read_count % 500000 == 0:
                print(encoded({"stage": "reviews", "read": read_count, "valid": valid}), flush=True)
        db.executemany("INSERT INTO reviews VALUES (?,?,?,?,?,?)", batch)
        db.execute("CREATE INDEX reviews_user_time ON reviews(user_id,timestamp,row_id)")
        set_stage(db, "reviews", {"source_rows": read_count, "valid_rows": valid, "skipped": dict(skipped), "raw_rating_value_counts": dict(raw_values), "valid_rating_value_counts": dict(valid_values), "rating_values": sorted(float(x) for x in valid_values)})
    if not stage_done(db, "candidates"):
        db.execute("DROP TABLE IF EXISTS candidates")
        db.execute("CREATE TABLE candidates(user_id TEXT PRIMARY KEY,target_row INTEGER,timestamp INTEGER,rating NUMERIC,history_count INTEGER,ties INTEGER,stratum TEXT,sample_hash TEXT)")
        counts = collections.Counter()
        batch, users = [], 0
        cursor = db.execute("SELECT * FROM reviews ORDER BY user_id,timestamp,row_id")
        for user_id, rows in itertools.groupby(cursor, key=lambda row: row[1]):
            users += 1
            summary = latest_summary(rows)
            if summary is None:
                continue
            last, n_history, ties = summary
            stratum = stratum_key(last[4], n_history)
            counts[stratum] += 1
            batch.append((user_id, last[0], last[3], last[4], n_history, ties, stratum, selection_hash(args.seed, domain, user_id)))
            if len(batch) >= 10000:
                db.executemany("INSERT INTO candidates VALUES (?,?,?,?,?,?,?,?)", batch)
                batch.clear()
        db.executemany("INSERT INTO candidates VALUES (?,?,?,?,?,?,?,?)", batch)
        db.execute("CREATE INDEX candidate_stratum_hash ON candidates(stratum,sample_hash,user_id)")
        set_stage(db, "candidates", {"source_users": users, "eligible_users": sum(counts.values()), "strata": dict(counts)})
    counts = stage_done(db, "candidates")["strata"]
    rating_values = stage_done(db, "reviews")["rating_values"]
    rating_values = [int(x) if float(x).is_integer() else x for x in rating_values]
    capacities = {str(rating): db.execute("SELECT COUNT(*) FROM candidates WHERE rating=?", (rating,)).fetchone()[0] for rating in rating_values}
    eligible = stage_done(db, "candidates")["eligible_users"]
    requested_per_rating = (eligible // 5) // len(rating_values) if rating_values else 0
    scan_report = {"config": config, "reviews": stage_done(db, "reviews"), "candidates": stage_done(db, "candidates"), "rating_values": rating_values, "last_rating_capacities": capacities, "requested_20pct_floor": eligible // 5, "requested_balanced_per_rating": requested_per_rating, "requested_balanced_total": requested_per_rating * len(rating_values), "max_balanced_total_without_replacement": len(rating_values) * min(capacities.values(), default=0), "twenty_percent_balanced_feasible": all(n >= requested_per_rating for n in capacities.values())}
    (args.output / "scan_report.json").write_text(json.dumps(scan_report, indent=2) + "\n")
    print(encoded({"stage": "scanned", **{k: v for k, v in scan_report.items() if k not in ("config", "reviews", "candidates")}}), flush=True)
    if args.scan_only:
        db.close()
        return
    if not rating_values or any(float(x) != int(x) for x in rating_values) or len(rating_values) > 20:
        raise ValueError("Non-integer/continuous or unexpectedly large rating scale; review scan_report before defining bins")
    per_rating = requested_per_rating if args.per_rating is None else args.per_rating
    if per_rating < 1 or any(n < per_rating for n in capacities.values()):
        raise ValueError("Insufficient unique users for requested equal quotas; inspect scan_report and obtain an explicit size decision")
    quotas = {}
    for rating in rating_values:
        class_counts = {stratum: count for stratum, count in counts.items() if float(stratum.split("|")[0]) == rating}
        quotas.update(proportional_quotas(class_counts, per_rating))
    if stage_done(db, "selection") and stage_done(db, "selection")["strata"] != quotas:
        raise ValueError("Existing selection has different quotas")
    if not stage_done(db, "selection"):
        db.execute("DROP TABLE IF EXISTS selected")
        db.execute("CREATE TABLE selected(user_id TEXT PRIMARY KEY)")
        for stratum, quota in sorted(quotas.items()):
            db.execute("INSERT INTO selected SELECT user_id FROM candidates WHERE stratum=? ORDER BY sample_hash,user_id LIMIT ?", (stratum, quota))
        set_stage(db, "selection", {"selected_users": sum(quotas.values()), "strata": quotas})
    if not stage_done(db, "places"):
        needed = {row[0] for row in db.execute("SELECT DISTINCT r.item_id FROM selected s JOIN reviews r ON s.user_id=r.user_id")}
        db.execute("DROP TABLE IF EXISTS places")
        db.execute("CREATE TABLE places(item_id TEXT PRIMARY KEY,safe_json TEXT)")
        batch, read_count, matched, duplicates = [], 0, 0, 0
        for _, obj in read_objects(args.places):
            read_count += 1
            item = safe_place(obj, args.version)
            if item is not None and item[0] in needed:
                # First source row is deterministic for a duplicate item ID.
                batch.append((item[0], encoded(item[1])))
                matched += 1
            if len(batch) >= 10000:
                db.executemany("INSERT OR IGNORE INTO places VALUES (?,?)", batch)
                db.commit()
                batch.clear()
        db.executemany("INSERT OR IGNORE INTO places VALUES (?,?)", batch)
        unique = db.execute("SELECT COUNT(*) FROM places").fetchone()[0]
        set_stage(db, "places", {"source_rows": read_count, "needed_items": len(needed), "matched_items": unique, "duplicate_matching_metadata_rows": matched - unique})
        del needed

    @functools.lru_cache(maxsize=65536)
    def get_place(item_id):
        row = db.execute("SELECT safe_json FROM places WHERE item_id=?", (item_id,)).fetchone()
        return json.loads(row[0]) if row else {}

    distributions = collections.Counter()
    history_lengths = []
    stamps = []
    record_path = args.output / "records.jsonl"
    with record_path.open("w", encoding="utf-8") as out:
        cursor = db.execute("SELECT r.* FROM selected s JOIN reviews r ON s.user_id=r.user_id ORDER BY r.user_id,r.timestamp DESC,r.row_id DESC")
        for _, rows in itertools.groupby(cursor, key=lambda row: row[1]):
            record = build_record(list(rows), get_place, version=args.version, scope=args.scope, domain=domain)
            out.write(encoded(record) + "\n")
            distributions[str(record["target"]["rating"])] += 1
            history_lengths.append(len(record["history"]))
            stamps.append(record["target"]["timestamp"])
    with (args.output / "selection.jsonl").open("w", encoding="utf-8") as out:
        names = ("user_id", "target_source_row", "target_timestamp", "target_rating", "history_count", "same_final_timestamp_other_rows_excluded", "stratum", "sample_hash")
        for row in db.execute("SELECT c.* FROM candidates c JOIN selected s ON c.user_id=s.user_id ORDER BY c.user_id"):
            out.write(encoded(dict(zip(names, row))) + "\n")
    if len(history_lengths) != sum(quotas.values()):
        raise AssertionError("Selected user/record count mismatch")
    manifest = {**config, "created_unix": int(time.time()), "builder": {"path": str(Path(__file__).resolve()), "sha256": sha256(__file__), "protocol_helper_sha256": sha256(Path(__file__).with_name("rating_ood_common.py"))},
        "reviews": stage_done(db, "reviews"), "candidates": stage_done(db, "candidates"), "selection": stage_done(db, "selection"), "places": stage_done(db, "places"),
        "records": len(history_lengths), "rating_values": rating_values, "rating_counts": dict(sorted(distributions.items())), "last_rating_capacities": capacities, "requested_20pct_floor": eligible // 5, "actual_user_fraction": len(history_lengths) / max(1, eligible), "explicit_per_rating_override": args.per_rating,
        "history": {"minimum": min(history_lengths, default=0), "maximum": max(history_lengths, default=0), "total": sum(history_lengths), "mean": sum(history_lengths) / max(1, len(history_lengths)), "order": "recent_first", "all_strictly_before_target": True},
        "target_timestamp_range": [min(stamps, default=None), max(stamps, default=None)],
        "protocol": {"sample_unit": "eligible_user_sequence", "target": "last interaction by (timestamp, source_row)", "selection": "equal actual rating options; proportional strict-history-length strata within each rating; SHA256 order within stratum", "history": "all interactions with timestamp strictly less than target timestamp", "ties": "highest source row is target; other maximum-timestamp rows excluded", "model_input_outcomes": "historical ratings only; target.rating is ground truth and MUST NOT be serialized to model input", "metadata_policy": "business title/categories only; snapshot metadata is not point-in-time versioned", "no_sequence_length_filter": True},
        "files": {name: {"sha256": sha256(args.output / name), "bytes": (args.output / name).stat().st_size} for name in ("records.jsonl", "selection.jsonl", "build_config.json", "scan_report.json")}}
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    (args.output / "COMPLETE").write_text(sha256(args.output / "manifest.json") + "\n")
    print(encoded({"complete": str(args.output), "records": manifest["records"], "rating_counts": manifest["rating_counts"]}), flush=True)


if __name__ == "__main__":
    main()
