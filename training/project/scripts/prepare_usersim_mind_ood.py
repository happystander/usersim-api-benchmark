#!/usr/bin/env python3
"""Prepare auditable, long-history MIND click candidates; CPU-only stdlib.

This produces a candidate pool, not the final token-budgeted Decider cache.
Only official pre-impression History is used, never outcome-derived history.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import re
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stable_hash(*parts: object) -> str:
    return hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def read_news(path: Path) -> dict[str, dict[str, str]]:
    result = {}
    with path.open(encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            row = raw.rstrip("\r\n").split("\t")
            if len(row) != 8:
                raise ValueError(f"news line {lineno}: expected 8 columns, got {len(row)}")
            if row[0] in result:
                raise ValueError(f"duplicate news id {row[0]}")
            result[row[0]] = dict(zip(
                ("news_id", "category", "subcategory", "title", "abstract", "url", "title_entities", "abstract_entities"), row
            ))
    return result


def parse_behavior(raw: str, lineno: int) -> dict:
    row = raw.rstrip("\r\n").split("\t")
    if len(row) != 5:
        raise ValueError(f"behavior line {lineno}: expected 5 columns, got {len(row)}")
    impression_id, user_id, timestamp, history, impressions = row
    candidates = []
    for token in impressions.split():
        news_id, label_text = token.rsplit("-", 1)
        if label_text not in ("0", "1"):
            raise ValueError(f"invalid click label {token}")
        candidates.append((news_id, int(label_text)))
    if len(candidates) != len({news_id for news_id, _ in candidates}):
        raise ValueError(f"repeated candidate in impression {impression_id}")
    return {
        "impression_id": impression_id, "user_id": user_id,
        "timestamp_raw": timestamp,
        "timestamp": dt.datetime.strptime(timestamp, "%m/%d/%Y %I:%M:%S %p").isoformat(),
        "history_ids": history.split(), "impressions": candidates, "line_number": lineno,
    }


def eligible_targets(behavior: dict, news: dict) -> list[tuple[str, int]]:
    # Repeated articles are legitimate historically, but exclude them to avoid
    # an easier re-click task and ensure the target item never appears as history.
    history = set(behavior["history_ids"])
    return [(nid, label) for nid, label in behavior["impressions"]
            if nid not in history and nid in news and clean(news[nid]["title"])]


def choose_target(behavior: dict, news: dict, seed: int) -> tuple[str, int] | None:
    eligible = eligible_targets(behavior, news)
    if not eligible:
        return None
    # Class assignment is seeded independently of observed outcomes. If that
    # class is absent, this impression is ineligible (no synthesized negative).
    label = int(stable_hash(seed, behavior["user_id"], "class"), 16) % 2
    choices = [nid for nid, y in eligible if y == label]
    if not choices:
        return None
    return min(choices, key=lambda nid: stable_hash(seed, behavior["impression_id"], nid)), label


def make_candidate(behavior: dict, target: tuple[str, int], news: dict, source_files: dict) -> dict:
    news_id, label = target
    item = news[news_id]
    history_ids = behavior["history_ids"]
    assert news_id not in history_ids
    assert all(nid in news and clean(news[nid]["title"]) for nid in history_ids)
    history_lines = []
    for nid in history_ids:
        previous = news[nid]
        category = "/".join(clean(previous[x]) for x in ("category", "subcategory"))
        history_lines.append(f"Clicked | {category} | {clean(previous['title'])}")
    prefix = (
        "Platform: Microsoft News. Task: predict a user's click on an exposed news article.\n"
        f"Impression time: {behavior['timestamp_raw']} (source timezone unspecified).\n"
        f"Target category: {clean(item['category'])}/{clean(item['subcategory'])}\n"
        f"Target title: {clean(item['title'])}\n"
        f"Target abstract: {clean(item['abstract']) or '[not provided]'}"
    )
    return {
        "id": f"mind_large_dev_{behavior['impression_id']}_{news_id}",
        "domain": "mind", "task": "click", "user_id": behavior["user_id"],
        "context_prefix": prefix, "history_lines": history_lines,
        "question": "Will this user click the target news article in this impression?",
        "options": ["No", "Yes"], "label": label, "option_values": [0, 1], "ordered": False,
        "metadata": {
            "dataset": "MIND-large", "source_split": "dev", "task_type": "binary",
            "target_source_id": f"{behavior['impression_id']}:{news_id}",
            "target_impression_id": behavior["impression_id"], "target_news_id": news_id,
            "target_timestamp": behavior["timestamp"], "target_timestamp_raw": behavior["timestamp_raw"],
            "timestamp_timezone": "not specified by source",
            "history_original_count": len(history_ids), "history_source_ids": history_ids,
            "history_order": "official History column order, chronological oldest to newest",
            "history_time_proof": "Official MIND documentation: History contains clicked news before this impression; timestamps for individual clicks are not released.",
            "history_scope": "Only the original supplied History column; no clicks inferred from any impression labels.",
            "target_absent_from_history": True, "one_target_per_impression": True,
            "behavior_line_number": behavior["line_number"], "source_files": source_files,
            "target_content_fields": ["category", "subcategory", "title", "abstract"],
            "history_content_fields": ["category", "subcategory", "title", "past click"],
            "excluded_target_fields": ["click label", "other impression outcomes", "impression candidate ordering", "URL", "entity annotations"],
            "counterfactual_or_synthetic_negative": False,
            "long_history_selection": "Longer official history first, seeded tie break; no model predictions used.",
        },
    }


def quantiles(values: list[int]) -> dict:
    values = sorted(values)
    if not values:
        return {}
    return {name: values[round((len(values) - 1) * q)]
            for name, q in (("min", 0), ("p10", .1), ("median", .5), ("p90", .9), ("max", 1))}


def build(raw_dir: Path, output_dir: Path, per_class: int = 3000, seed: int = 20261009, min_history: int = 51) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    news_path, behaviors_path = raw_dir / "news.tsv", raw_dir / "behaviors.tsv"
    news = read_news(news_path)
    source_files = {str(p.resolve()): sha256_file(p) for p in (news_path, behaviors_path)}
    best_by_user = {}
    counts = collections.Counter()
    raw_label_counts = collections.Counter()
    all_history_counts = []
    seen_impressions = set()
    with behaviors_path.open(encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            b = parse_behavior(raw, lineno)
            counts["raw_impressions"] += 1
            if b["impression_id"] in seen_impressions:
                raise ValueError(f"duplicate impression id {b['impression_id']}")
            seen_impressions.add(b["impression_id"])
            raw_label_counts.update(y for _, y in b["impressions"])
            all_history_counts.append(len(b["history_ids"]))
            if len(b["history_ids"]) < min_history:
                counts["excluded_history_below_minimum"] += 1
                continue
            if any(nid not in news or not clean(news[nid]["title"]) for nid in b["history_ids"]):
                counts["excluded_incomplete_history_content"] += 1
                continue
            target = choose_target(b, news, seed)
            if target is None:
                counts["excluded_no_eligible_assigned_class_target"] += 1
                continue
            counts["eligible_impressions"] += 1
            # At most one example per user; first prefer complete longer history,
            # then latest eligible impression, then stable impression tie break.
            key = (len(b["history_ids"]), b["timestamp"], stable_hash(seed, b["impression_id"]))
            old = best_by_user.get(b["user_id"])
            if old is None or key > old[0]:
                best_by_user[b["user_id"]] = (key, b, target)
    pools = {y: [] for y in (0, 1)}
    for _, b, target in best_by_user.values():
        pools[target[1]].append((b, target))
    for y in pools:
        pools[y].sort(key=lambda item: (-len(item[0]["history_ids"]), stable_hash(seed, item[0]["user_id"])))
        if len(pools[y]) < per_class:
            raise ValueError(f"class {y}: only {len(pools[y])} candidates, need {per_class}")
    records = [make_candidate(b, target, news, source_files)
               for y in (0, 1) for b, target in pools[y][:per_class]]
    records.sort(key=lambda row: stable_hash(seed, row["id"], "output"))
    assert len({row["id"] for row in records}) == len(records)
    assert len({row["user_id"] for row in records}) == len(records)
    output_path = output_dir / "candidates.jsonl"
    with output_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {
        "status": "CANDIDATES_READY_PENDING_NATIVE_TOKEN_PACKING", "dataset": "MIND-large dev",
        "seed": seed, "minimum_original_history": min_history, "news_count": len(news),
        "source_counts": dict(counts), "raw_impression_candidate_label_counts": dict(raw_label_counts),
        "raw_impression_history_quantiles": quantiles(all_history_counts),
        "eligible_unique_users": len(best_by_user), "eligible_unique_users_by_class": {y: len(pool) for y, pool in pools.items()},
        "candidate_count": len(records), "candidate_class_counts": dict(collections.Counter(row["label"] for row in records)),
        "candidate_unique_users": len(records), "candidate_unique_impressions": len(records),
        "candidate_history_quantiles": quantiles([len(row["history_lines"]) for row in records]),
        "candidate_history_quantiles_by_class": {y: quantiles([len(row["history_lines"]) for row in records if row["label"] == y]) for y in (0, 1)},
        "candidate_target_time_min": min(row["metadata"]["target_timestamp"] for row in records),
        "candidate_target_time_max": max(row["metadata"]["target_timestamp"] for row in records),
        "source_files": source_files, "candidate_file": str(output_path.resolve()), "candidate_sha256": sha256_file(output_path),
        "builder_sha256": sha256_file(Path(__file__)),
        "download_provenance": json.loads((raw_dir / "download_provenance.json").read_text()) if (raw_dir / "download_provenance.json").exists() else None,
        "protocol": {
            "target": "One actually exposed article from one eligible dev impression per user; 0/1 is that impression's observed non-click/click.",
            "pool": "First keep latest eligible impression among maximum-history impressions per user; then retain longest-history users independently within seeded assigned classes.",
            "class_selection": "User assigned No/Yes by SHA256(seed,user_id,'class') modulo 2 before checking candidates; target chosen by stable hash among actual exposed candidates of that class.",
            "selection_outcomes": "Only ground-truth balancing uses labels; no trained/zero-shot model output enters selection.",
            "history": "Only official past-click history in its supplied chronological order; complete metadata required. Target article removed by rejecting that target candidate, not deleting history.",
            "long_history": "At least 51 original known-title past clicks. Parent packer must keep the longest recent complete-line suffix fitting actual native tokenizer limit.",
            "context": "Target time/category/subcategory/title/abstract; history title/category/subcategory/past click only. No impression outcomes, label counts, or candidate order in model inputs.",
            "evaluation_scope": "Balanced, long-history external news-domain binary classification; not natural CTR/calibration, not the official full MIND ranking benchmark.",
            "license": "Microsoft Research License Terms, local noncommercial research/testing; no dataset redistribution.",
            "source_integrity_limitation": "Public third-party raw ZIP mirror. SHA verified against that mirror's LFS object; official current download gated and legacy Azure disabled, so official byte identity not established.",
        },
    }
    source_manifest = {
        "dataset": report["dataset"],
        "source_files": source_files,
        "download_provenance": report["download_provenance"],
        "source_counts": report["source_counts"],
        "news_count": report["news_count"],
        "documentation_files": {
            str(p.resolve()): sha256_file(p)
            for p in (raw_dir / "official_website.html", raw_dir / "dataset_description.md", raw_dir / "MSR_License_Data.pdf", raw_dir / "MSR_License_Data.txt")
            if p.exists()
        },
        "history_order": "Original official History sequence, chronological oldest to newest; no individual click timestamps published.",
        "license_summary": report["protocol"]["license"],
        "source_integrity_limitation": report["protocol"]["source_integrity_limitation"],
    }
    (output_dir / "source_manifest.json").write_text(json.dumps(source_manifest, ensure_ascii=False, indent=2) + "\n")
    (output_dir / "candidate_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    md = ["# MIND long-history click candidate pool", "", f"Status: {report['status']}", "", f"Candidates: {len(records):,}; No={per_class:,}, Yes={per_class:,}; one user and one impression per row.", "", f"History counts: `{json.dumps(report['candidate_history_quantiles'])}`.", ""]
    md.extend(f"- **{key}**: {value}" for key, value in report["protocol"].items())
    md.extend(["", f"Candidate SHA256: `{report['candidate_sha256']}`", "", "Sources: https://msnews.github.io/ ; https://github.com/msnews/msnews.github.io/blob/master/assets/doc/introduction.md ; download_provenance.json identifies the exact mirror commit.", ""])
    (output_dir / "PROTOCOL.md").write_text("\n".join(md))
    return report


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=root / "data/raw/MIND")
    parser.add_argument("--output-dir", type=Path, default=root / "data/processed/decider_usersim_ood4_20261009/mind")
    parser.add_argument("--per-class", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20261009)
    parser.add_argument("--min-history", type=int, default=51)
    args = parser.parse_args()
    report = build(args.raw_dir, args.output_dir, args.per_class, args.seed, args.min_history)
    print(json.dumps({k: report[k] for k in ("status", "candidate_count", "candidate_class_counts", "candidate_history_quantiles", "eligible_unique_users_by_class", "candidate_sha256")}, indent=2))


if __name__ == "__main__":
    main()
