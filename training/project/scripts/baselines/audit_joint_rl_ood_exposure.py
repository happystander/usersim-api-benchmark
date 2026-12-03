#!/usr/bin/env python3
"""Read-only identity-linkability audit; never use titles as identity mappings."""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile


DOMAINS = {
    "amazon_industrial": "Industrial_and_Scientific",
    "amazon_games": "Video_Games",
    "amazon_office": "Office_Products",
}
OOD = ("amazon_books", "amazon_movies", "google_local_2021_new_york")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pin(path, expected=None):
    path = Path(path).resolve()
    actual = sha(path)
    if expected is not None and actual != expected:
        raise ValueError(f"Changed evidence: {path}")
    return {"path": str(path), "sha256": actual, "bytes": path.stat().st_size}


def read_json(path):
    with Path(path).open() as f:
        return json.load(f)


def identity_result(train_domain, ood_domain):
    """Unknown mappings yield null counts, including coincidentally equal strings."""
    google = ood_domain.startswith("google_")
    return {
        "training_domain": train_domain,
        "ood_domain": ood_domain,
        "status": "not_auditable",
        "raw_user_join": "unavailable",
        "raw_item_join": "unavailable",
        "timestamp_join": "unavailable",
        "same_real_user_count": None,
        "same_real_item_count": None,
        "user_item_pair_overlap_count": None,
        "exact_user_item_timestamp_event_overlap_count": None,
        "training_history_contains_ood_target_item_count": None,
        "same_user_training_history_contains_ood_target_count": None,
        "reason": (
            "Training user and item IDs are author-local reindexes without inverse maps or timestamps. "
            + ("Google uses a different platform namespace and no verified cross-platform identity bridge is available."
               if google else
               "OOD uses Amazon2023 raw user_id and parent_asin; no verified local-index-to-raw-ID or 2018-to-2023 identity bridge is available.")
        ),
    }


def title_diagnostic(targets, inventories):
    """Exact nonempty string equality only: deliberately NOT an item/event join."""
    result = {}
    for name, titles in inventories.items():
        hits = [r for r in targets if r["title"] and r["title"] in titles]
        result[name] = {
            "ood_target_rows_with_exact_nonempty_title_string_match": len(hits),
            "matched_unique_title_strings": len({r["title"] for r in hits}),
            "examples": [
                {"row_uid": r["row_uid"], "ood_item_id": r["item_id"], "title": r["title"]}
                for r in hits[:5]
            ],
        }
    return result


def audit(root: Path, base: Path):
    evidence = {}
    def keep(path, expected=None):
        entry = pin(path, expected)
        evidence[str(Path(path).resolve())] = entry
        return entry

    joint = root / "data/processed/sidreasoner_joint_rl_20261021"
    run = root / "runs/sidreasoner_joint_rl4_20261021_v2/train/run_config.json"
    config = read_json(run)
    keep(run)
    keep(joint / "manifest.json", config["data_sha256"])
    keep(joint / "COMPLETE", config["data_complete_sha256"])
    manifest = read_json(joint / "manifest.json")
    author_summaries, inventories = {}, {}
    for domain, category in DOMAINS.items():
        source = manifest["author_sources"][domain]
        directory = Path(source["directory"])
        keep(directory / "manifest.json", source["manifest_sha256"])
        keep(directory / "COMPLETE", source["complete_sha256"])
        m = read_json(directory / "manifest.json")
        train_path, catalog_path = directory / "train.jsonl", directory / "catalog.json"
        keep(train_path, m["files"]["train.jsonl"]["sha256"])
        keep(catalog_path, m["files"]["catalog.json"]["sha256"])
        users, targets, histories = set(), set(), set()
        history_titles, target_titles, fields = set(), set(), set()
        count = history_presentations = 0
        for line in train_path.open():
            row = json.loads(line)
            fields.update(row)
            if row["domain"] != domain or row["split"] != "train":
                raise ValueError("Unexpected train domain/split")
            if not re.fullmatch(r"A[0-9]+", row["user_id"]):
                raise ValueError("Unexpected author user namespace")
            ids = row["history_item_ids"] + [row["target_item_id"]]
            if not all(re.fullmatch(r"[0-9]+", str(x)) for x in ids):
                raise ValueError("Unexpected author item namespace")
            count += 1
            users.add(row["user_id"])
            targets.add(row["target_item_id"])
            histories.update(row["history_item_ids"])
            history_presentations += len(row["history_item_ids"])
            history_titles.update(t for t in row["history_item_titles"] if t)
            if row["target_title"]:
                target_titles.add(row["target_title"])
        if count != config["domain_train_counts"][domain]:
            raise ValueError("Incomplete author training scan")
        catalog = read_json(catalog_path)
        inv = {
            "author_train_history_titles": history_titles,
            "author_train_target_titles": target_titles,
            "author_train_history_or_target_titles": history_titles | target_titles,
            "author_full_catalog_titles_not_claimed_all_seen": {x["title"] for x in catalog if x["title"]},
        }
        inventories[domain] = inv
        fields_suspect = [k for k in fields if any(s in k.lower() for s in ("timestamp", "reviewer", "asin", "unix", "raw_user"))]
        if fields_suspect:
            raise ValueError(f"Unanticipated raw identity evidence requires review: {fields_suspect}")
        csv_path = root / "data/processed/sidreasoner_official_20261015/Amazon/train" / f"{category}_5_2016-10-2018-11.csv"
        keep(csv_path, m["source_files_sha256"][str(csv_path)])
        with csv_path.open() as f:
            csv_fields = next(csv.reader(f))
        item_path = root / "data/processed/sidreasoner_official_20261015/Amazon/index" / f"{category}.item.json"
        keep(item_path)
        item_meta = read_json(item_path)
        meta_fields = sorted({k for item in item_meta.values() for k in item})
        author_summaries[domain] = {
            "category": category, "train_rows": count, "unique_local_users": len(users),
            "unique_target_local_items": len(targets), "unique_history_local_items": len(histories),
            "history_presentations": history_presentations,
            "author_train_row_fields_full_scan": sorted(fields),
            "csv_header": csv_fields, "item_metadata_fields_full_scan": meta_fields,
            "user_id_pattern_all_rows": "^A[0-9]+$ (author-local index, not raw reviewerID)",
            "item_id_pattern_all_rows": "^[0-9]+$ (author-local index, not raw ASIN)",
            "raw_user_id_available": False, "raw_asin_available": False, "event_timestamp_available": False,
            "inverse_mapping_available": False,
            "training_event_temporal_identity_auditable": False,
        }

    extraction_path = root / "data/processed/sidreasoner_official_20261015/extraction_manifest.json"
    extraction = read_json(extraction_path)
    keep(extraction_path)
    archive = Path(extraction["source_archive"])
    keep(archive, extraction["archive_sha256"])
    download_receipt = archive.with_name(archive.name + ".source.json")
    keep(download_receipt, extraction["download_source_sha256"])
    archive_schemas = {}
    with zipfile.ZipFile(archive) as z:
        directory_members = [entry.filename for entry in z.infolist() if entry.is_dir()]
        members = [entry.filename for entry in z.infolist() if not entry.is_dir()]
        if set(members) != {x["member"] for x in extraction["original_members"]}:
            raise ValueError("Archive central directory differs from extraction provenance")
        inverse_members = [n for n in members if re.search(r"user2id|item2id|user2index|item2index|remap|mapping", n, re.I)]
        if inverse_members:
            raise ValueError("Previously unavailable raw-ID mapping found; review instead of claiming unauditable")
        for member in members:
            if member.startswith("Amazon/index/") and member.endswith("item_enhanced_v2.json"):
                content = z.read(member)
                data = json.loads(content)
                archive_schemas[member] = {
                    "sha256": hashlib.sha256(content).hexdigest(), "items": len(data),
                    "all_top_level_item_keys_numeric": all(k.isdigit() for k in data),
                    "item_fields_full_scan": sorted({k for row in data.values() for k in row}),
                }
            elif member.startswith("Amazon/index/") and member.endswith("integrated_narrative.csv"):
                with z.open(member) as f:
                    fields = next(csv.reader(io.TextIOWrapper(f)))
                archive_schemas[member] = {"header": fields}

    # Audit every frozen input and label-sidecar UID, but do not consult label_index.
    test = base / "runs/data/test"
    ready = read_json(test / "READY.json")
    keep(test / "READY.json")
    keep(test / "inputs.jsonl", ready["inputs"]["sha256"])
    keep(test / "labels.jsonl", ready["labels"]["sha256"])
    counts, seen, ordered_uids = collections.Counter(), set(), []
    ood = {d: [] for d in OOD}
    with (test / "inputs.jsonl").open() as f, (test / "labels.jsonl").open() as g:
        for a, b in zip(f, g, strict=True):
            row, label = json.loads(a), json.loads(b)
            uid = row["row_uid"]
            if uid != label["row_uid"] or uid in seen:
                raise ValueError("OOD input/sidecar UID mismatch/duplicate")
            seen.add(uid)
            ordered_uids.append(uid)
            counts[row["domain"]] += 1
            if row["domain"] in ood:
                p = label["_provenance"]
                target = row["target_item"]
                ood[row["domain"]].append({
                    "row_uid": uid, "user_id": row["user_id"],
                    "item_id": target["item_id"], "title": target.get("title", ""),
                    "timestamp": p["target_timestamp"],
                })
    if len(seen) != 31695 or dict(counts) != ready["domains"]:
        raise ValueError("Frozen OOD7 completeness failure")
    ood_summary = {}
    for domain, rows in ood.items():
        source_manifest = root / "data/processed/decider_rating_ood_hist50_capped10k_v1" / domain / "manifest.json"
        keep(source_manifest)
        sm = read_json(source_manifest)
        years = collections.Counter(dt.datetime.fromtimestamp(x["timestamp"] / 1000, dt.timezone.utc).year for x in rows)
        ood_summary[domain] = {
            "rows": len(rows), "unique_users": len({x["user_id"] for x in rows}),
            "unique_target_items": len({x["item_id"] for x in rows}),
            "target_timestamp_unit": "unix_milliseconds", "target_year_counts": dict(sorted(years.items())),
            "target_timestamp_min": min(x["timestamp"] for x in rows),
            "target_timestamp_max": max(x["timestamp"] for x in rows),
            "user_namespace": "Google user_id" if domain.startswith("google") else "Amazon2023 user_id",
            "item_namespace": "Google gmap_id" if domain.startswith("google") else "Amazon2023 rating_only parent_asin",
            "raw_source_provenance_as_sealed": sm["raw_sources"],
        }

    source_files = [
        "vendor/SIDReasoner/README.md", "vendor/MiniOneRec/README.md",
        "vendor/MiniOneRec/convert_dataset.py", "vendor/MiniOneRec/data/amazon18_data_process.py",
        str(Path(__file__).resolve()),
    ]
    for f in source_files:
        keep(root / f)
    mini_commit = "5f4f733cfda387f7f6f8f158db0d300eed9471c6"
    primary = [
        {"url": "https://github.com/HappyPointer/SIDReasoner/blob/2575927501d3412100c02cd8921867ec1f60a4d4/README.md", "finding": "The official author release links Amazon.zip and acknowledges MiniOneRec; local download receipt pins the consumed release."},
        {"url": f"https://github.com/AkaliKong/MiniOneRec/blob/{mini_commit}/data/amazon18_data_process.py", "finding": "Maps raw reviewerID and ASIN to local numeric indices; inverse maps can be emitted as .user2id/.item2id, but are absent from the consumed author release."},
        {"url": f"https://github.com/AkaliKong/MiniOneRec/blob/{mini_commit}/convert_dataset.py", "finding": "CSV converter prefixes local numeric user indices with A and exports no raw user/ASIN/time columns. The date range in the CSV filename is hardcoded, so it does not certify event timestamps."},
        {"url": f"https://github.com/AkaliKong/MiniOneRec/blob/{mini_commit}/README.md", "finding": "Describes Amazon2018 data processing; modifications are needed for Amazon2023. This supports lineage, not an exact reconstruction of each released event."},
        {"url": "https://amazon-reviews-2023.github.io/", "finding": "Amazon2018 and Amazon2023 corpora have overlapping historical coverage; a newer release is not evidence of disjoint events."},
        {"url": "https://github.com/hyp1231/AmazonReviews2023/blob/main/benchmark_scripts/README.md", "finding": "The official rating_only benchmark columns are user_id,parent_asin,rating,timestamp; parent_asin is not automatically identical to a 2018 child ASIN."},
        {"url": "https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/index.html", "finding": "Amazon2018 contains historical reviews through October2018; no verified cross-release user/item identity bridge was obtained for this consumed author release."},
    ]
    pairs = []
    for train_domain in DOMAINS:
        for domain in OOD:
            entry = identity_result(train_domain, domain)
            entry["title_text_diagnostic_not_an_identity_or_event_join"] = title_diagnostic(ood[domain], inventories[train_domain])
            pairs.append(entry)
    return {
        "schema": "joint_rl_training_ood_exposure_audit_v1",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "COMPLETE_WITH_UNRESOLVED_IDENTITY_EXPOSURE",
        "identity_overlap_verification": "NOT_AUDITABLE_WITH_CONSUMED_AUTHOR_RELEASE",
        "no_leakage_claim_supported": False,
        "scope": {
            "training": "jointRL4 Amazon author train splits only; complements prior KuaiSAR/MovieLens isolation audit",
            "train_unique_questions": sum(config["domain_train_counts"].values()),
            "epochs": config["epochs"], "training_presentations": sum(config["domain_train_counts"].values()) * config["epochs"],
            "ood_identity_pairs_audited": 9, "ood7_full_rows_unchanged": len(seen),
            "ood7_counts": dict(counts),
            "ordered_ood7_uid_sha256": hashlib.sha256(canonical(ordered_uids)).hexdigest(),
            "sft_or_base_pretraining_exposure": "outside this audit; not certified clean",
        },
        "protocol": {
            "read_only_cpu_audit": True, "read_model_scores_or_predictions": False,
            "labels_sidecar_opened": True, "label_index_accessed_or_used": False,
            "labels_sidecar_fields_consulted": ["row_uid", "_provenance"],
            "training_or_test_rows_removed": 0, "model_or_dataset_mutations": 0,
            "test_labels_used_for_training_or_selection": False,
            "title_matching": "exact nonempty strings only; no normalization/fuzzy matching; not a raw-ID crosswalk",
            "unknown_overlap_counts": "null, never zero",
        },
        "conclusions": [
            "Real-user, ASIN/parent-ASIN, exact-event and training-history-to-OOD-target identity overlap cannot be quantified from the consumed reindexed author release.",
            "Different Amazon categories or release years do not establish zero contamination. Titles may coincide without proving the same product; titles may differ for the same product.",
            "The author CSV date suffix is not trusted as a timestamp bound because upstream conversion hardcodes it. Missing training event timestamps prevent chronological overlap verification.",
            "Google and Amazon namespaces are not directly comparable; no verified cross-platform real-user bridge is available. This does not prove that the real people are disjoint.",
            "Recover the precise author user2id/item2id maps and original timestamped interactions, then obtain a verified 2018-to-2023 raw-user/child-to-parent item crosswalk before claiming event-level cleanliness.",
            "All31695 frozen benchmark rows remain intact. This audit does not remove overlaps, select test cases, tune parameters or change models.",
        ],
        "training_domains": author_summaries,
        "ood_domains": ood_summary,
        "author_release_inverse_map_search": {
            "scope": "All79 ZIP non-directory member names; extracted original train CSV/item metadata; enhanced metadata and narrative CSV headers in the same release.",
            "archive_member_count": len(members), "archive_member_names": members,
            "archive_directory_member_count": len(directory_members),
            "inverse_map_member_matches": inverse_members,
            "archive_auxiliary_schema_observations": archive_schemas,
            "limitation": "No filename/schema-based search can prove that no unpublished mapping exists elsewhere; no verified mapping was available to this audit.",
        },
        "pairs": pairs,
        "primary_source_evidence": primary,
        "pinned_local_evidence": list(evidence.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--base", type=Path, default=Path("/data3/lyq/usersim_baselines_20261022"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.base / "runs/audits/joint_rl_training_ood_exposure.json"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite audit: {out}")
    result = audit(args.root.resolve(), args.base.resolve())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    complete = out.with_suffix(".COMPLETE.json")
    complete.write_text(json.dumps({
        "schema": "joint_rl_training_ood_exposure_audit_seal_v1",
        "status": result["status"], "audit": pin(out),
        "identity_overlap_verification": result["identity_overlap_verification"],
        "no_leakage_claim_supported": False,
    }, indent=2) + "\n")
    print(json.dumps({"out": str(out), "sha256": sha(out), "status": result["status"]}))


if __name__ == "__main__":
    main()
