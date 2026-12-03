#!/usr/bin/env python3
"""Prepare truthful, left-shifted Tenrec QB-video evaluation candidates on CPU.

This deliberately does not call the research mirror the complete official release,
does not invent timestamps/content, and does not manufacture negative exposures.
The common native Decider packer performs the final 10,000-token selection.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import heapq
import json
from pathlib import Path


TASKS = ("click", "like", "share", "follow")
FIELDS = ("user_id", "item_id", "click", "follow", "like", "share",
          "video_category", "watching_times", "gender", "age")
MIRROR_COMMIT = "de98dc3a49d549d3de1046b2625147dae43a29cc"
MIRROR_URL = ("https://raw.githubusercontent.com/TianhaoShi2001/DRFO/"
              + MIRROR_COMMIT + "/QB-video.zip")
QUESTIONS = {
    "click": "Will this user click the target video when it is shown?",
    "like": "Will this user like the target video during this exposure?",
    "share": "Will this user share the target video during this exposure?",
    "follow": "Will this user follow the target video's creator during this exposure?",
}
ORDER_BASIS = "official_user_order_claim_on_research_mirror"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rows(path: Path):
    """Source order is a 1-based data-row position, excluding the header."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Unexpected QB-video schema: {reader.fieldnames!r}")
        for source_order, raw in enumerate(reader, 1):
            row = {key: (None if raw[key] in ("\\N", "", "NULL") else int(raw[key]))
                   for key in FIELDS}
            if row["user_id"] is None or row["item_id"] is None:
                raise ValueError(f"Missing identity at source row {source_order}")
            if any(row[task] not in (0, 1) for task in TASKS):
                raise ValueError(f"Non-binary feedback at source row {source_order}")
            row["source_order"] = source_order
            yield row


def history_line(row: dict) -> str:
    observed = ",".join(task for task in TASKS if row[task]) or "none"
    category = row['video_category'] if row['video_category'] is not None else "unknown"
    watches = row['watching_times'] if row['watching_times'] is not None else "unknown"
    return (f"Video {row['item_id']} | type code {category} | "
            f"actions: {observed} | watch count {watches}")


def candidate(target: dict, history: list[dict], task: str, source_file: str,
              source_sha: str, max_history: int = 600) -> dict:
    if task not in TASKS:
        raise ValueError(task)
    if any(row["user_id"] != target["user_id"] or
           row["source_order"] >= target["source_order"] for row in history):
        raise ValueError("History must contain only the same user's earlier source rows")
    if any(a["source_order"] >= b["source_order"] for a, b in zip(history, history[1:])):
        raise ValueError("History source order must be strictly increasing")
    if max_history < 1:
        raise ValueError("max_history must be positive")
    suffix = history[-max_history:]
    source_id = f"QB-video.csv:{target['source_order']}"
    category = target['video_category'] if target['video_category'] is not None else "unknown"
    # Target features are deliberately restricted to information available before
    # the exposure; none of the target click/like/share/follow/watch fields enter.
    prefix = (
        "Predict this user's response to a recommended video on Tencent QQ Browser.\n"
        "The dataset provides anonymous video IDs and video type codes, but no "
        "titles or content descriptions. Type codes have no supplied semantic mapping.\n"
        "Past observed exposures are listed from oldest to newest; actions are "
        "logged binary feedback, and 'none' means none of the four actions occurred.\n"
        f"Target video: {target['item_id']}; video type code: {category}."
    )
    return {
        "id": f"tenrec_qb_video_{target['source_order']}_{task}",
        "domain": "tenrec", "task": task, "user_id": str(target["user_id"]),
        "context_prefix": prefix,
        "history_lines": [history_line(row) for row in suffix],
        "question": QUESTIONS[task], "options": ["No", "Yes"],
        "label": target[task], "option_values": [0, 1], "ordered": False,
        "metadata": {
            "dataset": "Tenrec QB-video research mirror subset",
            "target_source_id": source_id,
            "target_item_id": str(target["item_id"]),
            "source_order": target["source_order"],
            "history_original_count": len(history),
            "history_candidate_count": len(suffix),
            "history_source_ids": [f"QB-video.csv:{r['source_order']}" for r in suffix],
            "history_source_orders": [r["source_order"] for r in suffix],
            "history_candidate_truncated_oldest": len(history) - len(suffix),
            "source_files": [source_file], "source_sha256": source_sha,
            "source_mirror_url": MIRROR_URL, "source_mirror_commit": MIRROR_COMMIT,
            "chronology_basis": ORDER_BASIS,
            "timestamps_verified": False,
            "mirror_truncated": True,
            "not_official_hash_verified": True,
            "semantic_content_available": False,
            "target_feature_allowlist": ["item_id", "video_category"],
            "negative_definition": "logged binary zero on an observed exposure",
            "same_exposure_other_feedback_visible": False,
        },
    }


def build(input_path: Path, output_dir: Path, *, min_history: int = 51,
          pool_per_class: int = 900, max_history: int = 600, seed: int = 20261009) -> dict:
    if min_history < 1 or pool_per_class < 1 or max_history < min_history:
        raise ValueError("Invalid history or candidate pool limits")
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "candidates.jsonl"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite immutable candidates: {out}")
    source_sha = sha256(input_path)
    histories = collections.defaultdict(list)
    pools = {(t, y): [] for t in TASKS for y in (0, 1)}
    capacity = collections.Counter()
    positives = collections.Counter()
    items = set()
    n_rows = 0
    # Bounded heaps avoid retaining millions of candidate history copies.
    # Ranking uses only history length and a deterministic non-model hash.
    for row in read_rows(input_path):
        n_rows += 1
        uid = row["user_id"]
        hist = histories[uid]
        items.add(row["item_id"])
        for task in TASKS:
            positives[task] += row[task]
            if len(hist) < min_history:
                continue
            key = task, row[task]
            capacity[key] += 1
            tie = int.from_bytes(hashlib.sha256(
                f"{seed}:{task}:{row['source_order']}".encode()).digest()[:8], "big")
            rank = (min(len(hist), max_history), tie, row["source_order"], uid, len(hist))
            heap = pools[key]
            if len(heap) < pool_per_class:
                heapq.heappush(heap, rank)
            elif rank > heap[0]:
                heapq.heapreplace(heap, rank)
        hist.append(row)
    selected = []
    for task in TASKS:
        for label in (0, 1):
            for _, _, source_order, uid, hist_count in sorted(pools[(task, label)], reverse=True):
                target = histories[uid][hist_count]
                assert target["source_order"] == source_order
                selected.append(candidate(target, histories[uid][:hist_count], task,
                                          str(input_path.resolve()), source_sha, max_history))
    ids = [row["id"] for row in selected]
    assert len(ids) == len(set(ids))
    with out.open("x", encoding="utf-8") as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    pool_counts = collections.Counter((r["task"], r["label"]) for r in selected)
    class_report = {
        t: {str(y): {
            "eligible_exposures": capacity[(t, y)],
            "candidate_rows": pool_counts[(t, y)],
            "candidate_users": len({r['user_id'] for r in selected if r['task'] == t and r['label'] == y}),
            "minimum_original_history": min(r['metadata']['history_original_count'] for r in selected if r['task'] == t and r['label'] == y),
            "minimum_candidate_history": min(len(r['history_lines']) for r in selected if r['task'] == t and r['label'] == y),
        } for y in (0, 1)} for t in TASKS
    }
    report = {
        "status": "CANDIDATES_READY_WITH_SOURCE_LIMITATION",
        "source": {"file": str(input_path.resolve()), "sha256": source_sha,
                   "bytes": input_path.stat().st_size, "schema": list(FIELDS),
                   "rows": n_rows, "users": len(histories), "items": len(items),
                   "positive_counts": dict(positives), "mirror_url": MIRROR_URL,
                   "mirror_commit": MIRROR_COMMIT, "official_expected_rows": 2442299,
                   "official_expected_users": 34240, "official_expected_items": 130637,
                   "rows_match_official_total": n_rows == 2442299,
                   "mirror_truncated": True, "not_official_hash_verified": True,
                   "truncation_note": "1,048,575 data rows equals an Excel sheet row limit minus its header; truncation mechanism and full-file prefix identity are unverified."},
        "protocol": {"min_history": min_history, "history_candidate_cap": max_history,
                     "history_selection": "most recent complete source-ordered exposures",
                     "pool_per_class": pool_per_class, "seed": seed,
                     "ranking": "history length capped at candidate cap, then deterministic SHA256 tie break",
                     "chronology_basis": ORDER_BASIS, "timestamps_verified": False,
                     "real_exposure_negatives_only": True, "no_duplicate_padding": True,
                     "final_balancing": "Parent native packer selects 400 rows per task and option, if at least 51 complete rows fit the 10,000-token budget.",
                     "source_order_scope": "within-user only; not a global timestamp",
                     "same_exposure_cross_task_overlap_allowed": True,
                     "population": "long-history, option-balanced evaluation, not natural-rate calibration",
                     "semantic_content": "anonymous video IDs and type codes only; no titles, descriptions or category semantic mapping"},
        "candidate_count": len(selected), "candidate_counts": class_report,
        "candidate_unique_users": len({r['user_id'] for r in selected}),
        "candidate_unique_exposures": len({r['metadata']['target_source_id'] for r in selected}),
        "candidates_sha256": sha256(out),
        "citations": {
            "official_order": "https://github.com/yuangh-x/2022-NIPS-Tenrec/issues/2",
            "official_research_use": "https://github.com/yuangh-x/2022-NIPS-Tenrec/issues/12",
            "official_no_content_links": "https://github.com/yuangh-x/2022-NIPS-Tenrec/issues/14",
            "official_distribution_limits": "https://github.com/yuangh-x/2022-NIPS-Tenrec/issues/19",
            "mirror_raw_data_claim": "https://github.com/TianhaoShi2001/DRFO",
            "official_paper": "https://papers.neurips.cc/paper_files/paper/2022/file/4ad4fc1528374422dd7a69dea9e72948-Paper-Datasets_and_Benchmarks.pdf",
        },
    }
    (output_dir / "candidate_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/Tenrec/QB-video.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/decider_usersim_ood4_20261009/tenrec"))
    parser.add_argument("--min-history", type=int, default=51)
    parser.add_argument("--pool-per-class", type=int, default=900)
    parser.add_argument("--max-history", type=int, default=600)
    parser.add_argument("--seed", type=int, default=20261009)
    args = parser.parse_args()
    report = build(args.input, args.output_dir, min_history=args.min_history,
                   pool_per_class=args.pool_per_class, max_history=args.max_history, seed=args.seed)
    print(json.dumps({k: report[k] for k in ("status", "candidate_count", "candidate_unique_users", "candidate_unique_exposures", "candidate_counts")}, indent=2))


if __name__ == "__main__":
    main()
