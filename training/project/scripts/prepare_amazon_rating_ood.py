#!/usr/bin/env python3
"""Official Amazon 5-core -> 20% user-sequence last-rating OOD data, CPU only.

The default is a read-only plan. --download explicitly fetches the selected
official release, and --build creates a new immutable local benchmark.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from functools import lru_cache
import gzip
import hashlib
import html
import itertools
import json
import math
from pathlib import Path
import sqlite3
import time

from rating_ood_common import allocate_quotas, balanced_plan, proportional_quotas, selection_hash, stratum_key

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = {"amazon_books": "Books", "amazon_movies": "Movies_and_TV"}
SOURCES = {
    "2014": {
        "home": "https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html",
        "base": "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/",
        "review_names": "reviews_{category}_5.json.gz",
        "meta_names": "meta_{category}.json.gz",
        "sizes": {"Books": (3223678899, 825767823), "Movies_and_TV": (708988936, 99875519)},
        "reviews": {"Books": 8898041, "Movies_and_TV": 1697533},
        "timestamp_multiplier": 1000,
    },
    "2023": {
        "home": "https://amazon-reviews-2023.github.io/data_processing/5core.html",
        "base": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/",
        "review_names": "benchmark/5core/rating_only/{category}.csv.gz",
        "meta_names": "raw/meta_categories/meta_{category}.jsonl.gz",
        "sizes": {"Books": (144479502, 4942125770), "Movies_and_TV": (111047519, 271381871)},
        "timestamp_multiplier": 1,
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def log(event, **fields):
    print(json.dumps(dict(event=event, time=datetime.now(timezone.utc).isoformat(), **fields)), flush=True)


def source_spec(version, domain):
    source, category = SOURCES[version], DOMAINS[domain]
    rows = []
    for i, kind in enumerate(("review", "meta")):
        remote = source[kind + "_names"].format(category=category)
        rows.append(dict(kind=kind, url=source["base"] + remote,
                         filename=Path(remote).name, expected_bytes=source["sizes"][category][i]))
    return rows


def fetch(spec, dest):
    """Resume a range-capable official download; never import or execute data."""
    import requests
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / spec["filename"]
    proof = path.with_suffix(path.suffix + ".source.json")
    if path.exists():
        if path.stat().st_size != spec["expected_bytes"]:
            raise ValueError(f"Unexpected existing raw file size: {path}")
        if not proof.exists():
            raise ValueError(f"Existing raw file lacks provenance: {path}")
        info = json.loads(proof.read_text())
        if info["sha256"] != sha256(path) or info["url"] != spec["url"]:
            raise ValueError(f"Existing raw provenance mismatch: {path}")
        return info
    head = requests.head(spec["url"], allow_redirects=True, timeout=60)
    head.raise_for_status()
    if int(head.headers.get("Content-Length", -1)) != spec["expected_bytes"]:
        raise ValueError(f"Official source size changed, review source pin first: {spec['url']}")
    partial = path.with_suffix(path.suffix + ".partial")
    partial_pin = partial.with_suffix(partial.suffix + ".source.json")
    identity = {"url": spec["url"], "bytes": spec["expected_bytes"], "etag": head.headers.get("ETag"), "last_modified": head.headers.get("Last-Modified")}
    if partial.exists() and (not partial_pin.exists() or json.loads(partial_pin.read_text()) != identity):
        raise ValueError("Partial download source identity changed; manual review required")
    dump(partial_pin, identity)
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > spec["expected_bytes"]:
        raise ValueError("Partial source exceeds official size")
    if offset < spec["expected_bytes"]:
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with requests.get(spec["url"], headers=headers, stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            if offset and (response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")):
                raise ValueError("Server did not honor resume range")
            last_report = offset
            with partial.open("ab" if offset else "wb") as f:
                for chunk in response.iter_content(4 * 1024 * 1024):
                    f.write(chunk)
                    offset += len(chunk)
                    if offset - last_report >= 256 * 1024 * 1024:
                        log("download", file=path.name, bytes=offset, total=spec["expected_bytes"])
                        last_report = offset
    if partial.stat().st_size != spec["expected_bytes"]:
        raise ValueError("Incomplete official download")
    info = dict(identity, filename=path.name, sha256=sha256(partial),
                checksum_note="Local SHA-256; publisher URL/size/ETag pinned. No publisher SHA-256 was provided.")
    partial.replace(path)
    dump(proof, info)
    log("download_complete", file=path.name, bytes=path.stat().st_size, sha256=info["sha256"])
    return info


def json_records(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # Official 2014 metadata uses Python-literal dictionaries.
                yield ast.literal_eval(line)


def review_records(path, version):
    if version == "2023":
        with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
            yield from csv.DictReader(f)
    else:
        yield from json_records(path)


def extract_review(row, version):
    if version == "2014":
        uid, item, rating, timestamp = row.get("reviewerID"), row.get("asin"), row.get("overall"), row.get("unixReviewTime")
    else:
        uid, item, rating, timestamp = row.get("user_id"), row.get("parent_asin"), row.get("rating"), row.get("timestamp")
    value, stamp = float(rating), int(timestamp)
    if not isinstance(uid, str) or not uid or not isinstance(item, str) or not item or not math.isfinite(value) or stamp <= 0:
        raise ValueError("Invalid identity, rating or timestamp")
    rating = int(value) if value.is_integer() else value
    return uid, item, rating, stamp * SOURCES[version]["timestamp_multiplier"]


def safe_metadata(row, version):
    item = row.get("asin" if version == "2014" else "parent_asin")
    title = row.get("title") or ""
    if not isinstance(title, str):
        title = ""
    title = " ".join(html.unescape(title).split())
    categories = row.get("categories") or []
    if not isinstance(categories, list):
        categories = []
    # Only static identifying fields; never average_rating/rating_number/price,
    # salesRank, related-items, review summary/text, or helpfulness votes.
    return item, title, categories


def safe_attributes(row):
    """Static identity attributes only; never ratings, reviews, or aggregates."""
    def names(value, limit):
        values = value if isinstance(value, list) else [value]
        result = []
        for value in values:
            if isinstance(value, str):
                value = " ".join(html.unescape(value).split())
                if value and value.casefold() not in {"none", "null", "n/a", "unknown", "not specified"}:
                    result.append(value)
        return result[:limit]
    details = row.get("details") or {}
    if not isinstance(details, dict):
        details = {}
    author = row.get("author") or {}
    attrs = {
        "directors": names(details.get("Directors") or details.get("Director"), 5),
        "starring": names(details.get("Starring"), 5),
        "studio": names(details.get("Studio"), 2),
        "authors": names(author.get("name") if isinstance(author, dict) else None, 5),
    }
    category = row.get("main_category")
    if isinstance(category, str) and category.strip():
        attrs["main_category"] = " ".join(category.split())
    return {k: v for k, v in attrs.items() if v}


def content_semantics(item):
    return bool(item.get("title") or any(item.get("attributes", {}).get(k) for k in ("directors", "starring", "studio", "authors")))


def summarize_user(rows):
    """Rows are (source_row, uid, item, rating, ms); one latest target."""
    target = max(rows, key=lambda row: (row[4], row[0]))
    history = [row for row in rows if row[4] < target[4]]
    return target, history, len(rows) - len(history) - 1


def scan_capacity(version, domain, raw, out, seed):
    """Scan ALL interactions; retain compact user summaries, not review text."""
    out.mkdir(parents=True, exist_ok=True)
    source = source_spec(version, domain)[0]
    path = raw / source["filename"]
    proof = json.loads(path.with_suffix(path.suffix + ".source.json").read_text())
    if sha256(path) != proof["sha256"] or proof["url"] != source["url"]:
        raise ValueError("Source checksum/provenance mismatch")
    users, raw_values, numeric_values, invalid = {}, Counter(), Counter(), Counter()
    count = 0
    started = time.monotonic()
    for row_index, row in enumerate(review_records(path, version)):
        count += 1
        raw_rating = row.get("overall" if version == "2014" else "rating")
        raw_values[str(raw_rating)] += 1
        try:
            numeric = float(raw_rating)
            if not math.isfinite(numeric):
                raise ValueError("Nonfinite rating")
            numeric_values[format(numeric, "g")] += 1
        except (TypeError, ValueError, OverflowError):
            invalid["missing_or_nonfinite_rating"] += 1
            continue
        try:
            uid, item, rating, timestamp = extract_review(row, version)
        except (ValueError, TypeError, OverflowError):
            invalid["invalid_identity_or_timestamp"] += 1
            continue
        previous = users.get(uid)
        if previous is None:
            users[uid] = (1, timestamp, 1, row_index, rating, item)
        else:
            n, latest, ties, old_row, old_rating, old_item = previous
            if timestamp > latest:
                users[uid] = (n + 1, timestamp, 1, row_index, rating, item)
            elif timestamp == latest:
                users[uid] = (n + 1, timestamp, ties + 1, row_index, rating, item)
            else:
                users[uid] = (n + 1, latest, ties, old_row, old_rating, old_item)
        if count % 1000000 == 0:
            log("capacity_scan", domain=domain, rows=count, users=len(users), elapsed_s=round(time.monotonic()-started, 1))
    strata, capacities, no_history, with_ties = Counter(), Counter(), 0, 0
    population = out / "eligible_users.jsonl"
    with population.open("w", encoding="utf-8") as f:
        for uid, (n, timestamp, ties, target_row, rating, item) in sorted(users.items()):
            history_count = n - ties
            if not history_count:
                no_history += 1
                continue
            key = format(rating, "g")
            stratum = stratum_key(rating, history_count)
            strata[stratum] += 1
            capacities[key] += 1
            with_ties += int(ties > 1)
            f.write(json.dumps(dict(user_id=uid, total_interactions=n, target_timestamp=timestamp, target_source_row=target_row, target_item_id=item, target_rating=rating, history_count=history_count, same_timestamp_events_excluded=ties-1, stratum=stratum, sample_hash=selection_hash(seed, domain, uid))) + "\n")
    values = [float(v) for v in sorted(numeric_values, key=float)]
    values = [int(v) if v.is_integer() else v for v in values]
    for value in values:
        capacities.setdefault(format(value, "g"), 0)
    plan = balanced_plan(dict(capacities))
    audit = dict(domain=domain, source_version=version, source_subset="official_5core", source=proof,
                 raw_interactions=count, raw_rating_value_counts=dict(raw_values), numeric_rating_counts=dict(sorted(numeric_values.items(), key=lambda kv: float(kv[0]))),
                 rating_values=values, raw_numeric_rating_min=min(values), raw_numeric_rating_max=max(values), invalid_rows=dict(invalid),
                 all_users=len(users), eligible_users=len(users)-no_history, ineligible_no_strict_history=no_history,
                 eligible_users_with_tied_latest_timestamp=with_ties, eligible_last_rating_counts=dict(sorted(capacities.items(), key=lambda kv: float(kv[0]))),
                 eligible_strata=dict(sorted(strata.items())), balanced_twenty_percent_plan=plan,
                 eligible_users_file=population.name, eligible_users_sha256=sha256(population), seed=seed,
                 timestamp_unit="unix_milliseconds", elapsed_s=round(time.monotonic()-started, 3),
                 protocol="One latest (timestamp,source_row) target per user; only strict earlier timestamps are history. Actual raw numeric rating support defines options; no preset 1..5 filter.")
    dump(out / "population_audit.json", audit)
    log("capacity_complete", domain=domain, rating_values=values, capacities=dict(capacities), plan=plan, path=str(out / "population_audit.json"))
    return audit


def build(version, domain, raw, out, seed, balance_policy="strict20percent", population_dir=None):
    """Export approved balanced selection; retain every strict earlier event."""
    if (out / "COMPLETE").exists() or (out / "sequences.sqlite").exists():
        raise FileExistsError(f"Refusing to overwrite a previous build: {out}")
    population_dir = population_dir or out
    audit_path = population_dir / "population_audit.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else scan_capacity(version, domain, raw, population_dir, seed)
    if audit["seed"] != seed or audit["domain"] != domain or audit["source_version"] != version:
        raise ValueError("Population audit identity differs from requested build")
    population = population_dir / audit["eligible_users_file"]
    if sha256(population) != audit["eligible_users_sha256"]:
        raise ValueError("Population file identity mismatch")
    plan = audit["balanced_twenty_percent_plan"]
    if balance_policy not in ("max-balanced", "strict20percent"):
        raise ValueError("Unknown explicit balance policy")
    if not plan["feasible"] and balance_policy == "strict20percent":
        raise ValueError("20% and equal classes are infeasible without replacement; inspect population_audit.json and choose an explicit balance policy")
    per_rating = min(plan["requested_per_rating"], plan["maximum_per_rating"])
    if not per_rating:
        raise ValueError("No nonempty balanced selection exists")
    specs = source_spec(version, domain)
    provenance = []
    for spec in specs:
        path = raw / spec["filename"]
        proof = json.loads(path.with_suffix(path.suffix + ".source.json").read_text())
        if proof["url"] != spec["url"] or proof["bytes"] != spec["expected_bytes"] or path.stat().st_size != spec["expected_bytes"] or sha256(path) != proof["sha256"]:
            raise ValueError(f"Raw source identity mismatch: {path}")
        provenance.append(proof)
    if provenance[0]["sha256"] != audit["source"]["sha256"]:
        raise ValueError("Population audit used a different raw source")
    out.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(out / "sequences.sqlite")
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("PRAGMA cache_size=-131072")
    db.execute("CREATE TABLE users(uid TEXT PRIMARY KEY,stratum TEXT,sample_hash TEXT,payload TEXT)")
    batch = []
    with population.open() as f:
        for line in f:
            row = json.loads(line)
            batch.append((row["user_id"], row["stratum"], row["sample_hash"], line.strip()))
            if len(batch) >= 20000:
                db.executemany("INSERT INTO users VALUES(?,?,?,?)", batch)
                batch.clear()
    if batch:
        db.executemany("INSERT INTO users VALUES(?,?,?,?)", batch)
    db.execute("CREATE INDEX by_stratum_hash ON users(stratum,sample_hash,uid)")
    db.commit()
    quotas = {}
    for rating in audit["rating_values"]:
        counts = {k: n for k, n in audit["eligible_strata"].items() if k.split("|", 1)[0] == format(rating, "g")}
        quotas.update(proportional_quotas(counts, per_rating))
    selected = {}
    for stratum, quota in sorted(quotas.items()):
        for (payload,) in db.execute("SELECT payload FROM users WHERE stratum=? ORDER BY sample_hash,uid LIMIT ?", (stratum, quota)):
            row = json.loads(payload)
            selected[row["user_id"]] = row
    expected = per_rating * len(audit["rating_values"])
    if len(selected) != expected:
        raise ValueError("Balanced selection count mismatch")
    log("selected_users", domain=domain, selected=expected, each_rating=per_rating, fraction=expected/audit["eligible_users"])
    db.execute("CREATE TABLE history(source_row INTEGER PRIMARY KEY,uid TEXT,item TEXT,rating REAL,timestamp INTEGER)")
    needed_items = {row["target_item_id"] for row in selected.values()}
    batch, stored, target_checks = [], 0, 0
    for index, raw_row in enumerate(review_records(raw / specs[0]["filename"], version)):
        try:
            uid, item, rating, timestamp = extract_review(raw_row, version)
        except (ValueError, TypeError, OverflowError):
            continue
        row = selected.get(uid)
        if row is None:
            continue
        if index == row["target_source_row"]:
            assert (item, rating, timestamp) == (row["target_item_id"], row["target_rating"], row["target_timestamp"])
            target_checks += 1
        if timestamp < row["target_timestamp"]:
            batch.append((index, uid, item, rating, timestamp))
            needed_items.add(item)
            stored += 1
            if len(batch) >= 20000:
                db.executemany("INSERT INTO history VALUES(?,?,?,?,?)", batch)
                batch.clear()
    if batch:
        db.executemany("INSERT INTO history VALUES(?,?,?,?,?)", batch)
    if stored != sum(r["history_count"] for r in selected.values()) or target_checks != expected:
        raise ValueError("Source re-read disagrees with target/history population audit")
    db.execute("CREATE INDEX history_by_user ON history(uid,timestamp,source_row)")
    db.execute("CREATE TABLE items(item TEXT PRIMARY KEY,title TEXT,categories TEXT,attributes TEXT)")
    db.commit()
    log("history_extracted", domain=domain, events=stored, needed_items=len(needed_items))
    batch, meta_count = [], 0
    for raw_row in json_records(raw / specs[1]["filename"]):
        meta_count += 1
        item = raw_row.get("asin" if version == "2014" else "parent_asin")
        if item in needed_items:
            item, title, categories = safe_metadata(raw_row, version)
            batch.append((item, title, json.dumps(categories, ensure_ascii=False), json.dumps(safe_attributes(raw_row), ensure_ascii=False)))
            if len(batch) >= 20000:
                db.executemany("INSERT OR IGNORE INTO items VALUES(?,?,?,?)", batch)
                batch.clear()
        if meta_count % 500000 == 0:
            log("ingest_metadata", domain=domain, rows=meta_count)
    if batch:
        db.executemany("INSERT OR IGNORE INTO items VALUES(?,?,?,?)", batch)
    db.commit()

    @lru_cache(maxsize=100000)
    def item_fields(item):
        row = db.execute("SELECT title,categories,attributes FROM items WHERE item=?", (item,)).fetchone()
        return (row[0], json.loads(row[1]), json.loads(row[2])) if row else ("", [], {})

    def item_record(item, timestamp, rating):
        title, categories, attributes = item_fields(item)
        value = int(rating) if float(rating).is_integer() else rating
        return dict(item_id=item, title=title, categories=categories, attributes=attributes, timestamp=timestamp, rating=value)

    rating_counts, missing_target, missing_history = Counter(), 0, 0
    semantic_targets, semantic_history = 0, 0
    test_path, selection_path = out / "test.jsonl", out / "selected_users.jsonl"
    with test_path.open("w", encoding="utf-8") as f, selection_path.open("w", encoding="utf-8") as sf:
        for n, (uid, row) in enumerate(sorted(selected.items()), 1):
            target = item_record(row["target_item_id"], row["target_timestamp"], row["target_rating"])
            raw_history = list(db.execute("SELECT source_row,item,rating,timestamp FROM history WHERE uid=? ORDER BY timestamp DESC,source_row DESC", (uid,)))
            history = [item_record(item, timestamp, rating) for _, item, rating, timestamp in raw_history]
            assert len(history) == row["history_count"] and all(r["timestamp"] < target["timestamp"] for r in history)
            missing_target += int(not target["title"])
            missing_history += sum(not h["title"] for h in history)
            semantic_targets += int(content_semantics(target))
            semantic_history += sum(content_semantics(h) for h in history)
            record = dict(id=f"{domain}:amazon{version}:row{row['target_source_row']}", domain=domain, user_id=uid, target=target, history=history,
                          metadata=dict(target_source_row=row["target_source_row"], history_source_rows=[r[0] for r in raw_history],
                          timestamp_unit="unix_milliseconds", history_count=len(history), same_timestamp_events_excluded=row["same_timestamp_events_excluded"],
                          history_order="most_recent_first", split="test", source_version=version, source_subset="official_5core", selection_stratum=row["stratum"], seed=seed))
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            sf.write(json.dumps(row, ensure_ascii=False) + "\n")
            rating_counts[format(target["rating"], "g")] += 1
            if n % 10000 == 0:
                log("export", domain=domain, users=n, total=expected)
    db.close()
    if set(rating_counts.values()) != {per_rating}:
        raise ValueError("Exported target labels are not exactly balanced")
    manifest = dict(schema_version=3, content_version=2, domain=domain, rating_values=audit["rating_values"], selected_users=expected, n_records=expected,
                    selected_fraction=expected/audit["eligible_users"], rating_counts=dict(sorted(rating_counts.items(), key=lambda kv: float(kv[0]))),
                    source_version=version, source_subset="official_5core", sources=provenance, population_audit_path=str(audit_path), population_audit_sha256=sha256(audit_path),
                    population_audit=audit, selected_strata=quotas, balance_policy=balance_policy,
                    requested_twenty_percent_count=plan["requested_twenty_percent_count"],
                    reduction_from_twenty_percent=plan["requested_twenty_percent_count"]-expected,
                    reduction_reason="rare-rating capacity plus indivisible equal-class count" if not plan["feasible"] else "equal-class integer rounding only",
                    script_sha256=sha256(Path(__file__)), protocol_helper_sha256=sha256(Path(__file__).with_name("rating_ood_common.py")),
                    total_history_events=stored, metadata_rows=meta_count, missing_target_titles=missing_target, missing_history_titles=missing_history,
                    content_semantics_definition="Nonempty title or directors/starring/studio/authors; domain-only category/main_category excluded",
                    target_content_semantics_available=semantic_targets, target_content_semantics_available_fraction=semantic_targets/expected,
                    history_content_semantics_available=semantic_history, history_content_semantics_available_fraction=semantic_history/stored,
                    protocol=dict(sample_unit="user_sequence", target="one latest (timestamp, source_row) interaction", history="all strict earlier interactions in this official release/domain/5-core",
                    sampling="equal actual-rating class quotas without replacement; preserve natural history-length mix within each class using Hamilton then SHA256(seed NUL domain NUL user_id)",
                    timestamp_unit="unix_milliseconds", target_rating="ground truth only; evaluator must never render target.rating",
                    history_truncation="none in exported JSONL; evaluator retains target and drops oldest whole history entries to shared 8192-token budget",
                    forbidden_prompt_fields=["target rating", "target review text/summary", "aggregate average rating", "rating counts", "helpful votes", "sales rank", "related items", "price"],
                    attribute_policy={"main_category":"source string", "directors":"details.Directors or details.Director, at most 5 strings", "starring":"details.Starring, at most 5 strings", "studio":"details.Studio, at most 2 strings", "authors":"author.name only, at most 5 strings"},
                    item_metadata_limitation="Static title/categories/identity attributes at crawl have no historical versions; not a complete time-stamped catalog.", seed=seed),
                    files={"test.jsonl":dict(sha256=sha256(test_path), rows=expected), "selected_users.jsonl":dict(sha256=sha256(selection_path), rows=expected)})
    dump(out / "manifest.json", manifest)
    dump(out / "COMPLETE", dict(manifest_sha256=sha256(out / "manifest.json"), n_records=expected))
    log("complete", domain=domain, selected=expected, path=str(out))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=list(SOURCES), default="2014")
    parser.add_argument("--domains", nargs="+", choices=list(DOMAINS), default=list(DOMAINS))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--scan", action="store_true", help="Audit complete raw numeric support and last-rating class capacities without exporting a test set")
    parser.add_argument("--balance-policy", choices=["max-balanced", "strict20percent"], default="strict20percent", help="max-balanced explicitly prioritizes equal classes without replacement, capped at the 20% goal")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--out-root", type=Path)
    parser.add_argument("--population-root", type=Path, help="Reuse the previously audited complete user population without changing selection")
    args = parser.parse_args()
    raw = args.raw_root or ROOT / f"data/raw/Amazon{args.version}_5core"
    out = args.out_root or ROOT / f"data/processed/amazon{args.version}_rating_ood20_v2"
    plans = {domain: source_spec(args.version, domain) for domain in args.domains}
    if not args.download and not args.build and not args.scan:
        print(json.dumps(dict(version=args.version, domains=plans, raw_root=str(raw), out_root=str(out), total_download_bytes=sum(s["expected_bytes"] for specs in plans.values() for s in specs), sample_unit="20% eligible user sequences; each contributes exactly their final interaction"), indent=2))
        return
    if args.download:
        jobs = [(spec, raw) for specs in plans.values() for spec in specs]
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda pair: fetch(*pair), jobs))
    if args.build:
        for domain in args.domains:
            build(args.version, domain, raw, out / domain, args.seed, args.balance_policy, args.population_root / domain if args.population_root else None)
    if args.scan:
        for domain in args.domains:
            scan_capacity(args.version, domain, raw, out / domain, args.seed)


if __name__ == "__main__":
    main()
