#!/usr/bin/env python3
"""Freeze a user-authorized <=10k/domain balanced subset; copy full source lines."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from rating_ood_common import proportional_quotas, selection_hash, stratum_key

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    ROOT / "data/processed/amazon2023_rating_ood20_v2/amazon_books/test.jsonl",
    ROOT / "data/processed/amazon2023_rating_ood20_v2/amazon_movies/test.jsonl",
    ROOT / "data/processed/google_local_2021_new_york_rating_ood_v1/records.jsonl",
]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def build(source, out, cap=10000, seed=42):
    source = Path(source).resolve()
    parent_path = source.with_name("manifest.json")
    parent = json.loads(parent_path.read_text())
    marker_text = source.with_name("COMPLETE").read_text().strip()
    try:
        marker = json.loads(marker_text)
    except json.JSONDecodeError:
        marker = marker_text
    marker_sha = marker.get("manifest_sha256") if isinstance(marker, dict) else marker
    if sha(parent_path) != marker_sha:
        raise ValueError("Parent COMPLETE/manifest mismatch")
    domain, values = parent["domain"], parent["rating_values"]
    if values != sorted(set(values)) or cap < len(values) or cap % len(values):
        raise ValueError("Cap must divide equally among actual rating classes")
    out = Path(out) / domain
    if out.exists():
        raise FileExistsError(f"Immutable capped output already exists: {out}")
    groups, parent_ratings, source_hash = defaultdict(list), Counter(), hashlib.sha256()
    count, offset = 0, 0
    with source.open("rb") as f:
        for index, line in enumerate(f):
            source_hash.update(line)
            row = json.loads(line)
            uid = str(row["user_id"])
            if row["domain"] != domain or row["target"]["rating"] not in values or not row["history"]:
                raise ValueError("Parent row does not match frozen domain/rating scale")
            rating, n_history = row["target"]["rating"], len(row["history"])
            key = stratum_key(rating, n_history)
            groups[key].append((selection_hash(seed, domain, uid), index, offset, uid, row["id"]))
            parent_ratings[str(rating)] += 1
            count += 1
            offset += len(line)
    parent_file = parent["files"][source.name]
    if source_hash.hexdigest() != parent_file["sha256"]:
        raise ValueError("Parent records SHA mismatch")
    expected = parent.get("n_records", parent.get("records"))
    if count != expected:
        raise ValueError("Parent record count mismatch")
    per_rating = cap // len(values)
    quotas, selected = {}, []
    for value in values:
        counts = {k: len(v) for k, v in groups.items() if k.split("|", 1)[0] == format(value, "g")}
        q = proportional_quotas(counts, per_rating)
        quotas.update(q)
        for key, amount in q.items():
            selected.extend(sorted(groups[key])[:amount])
    selected.sort(key=lambda value: value[1])
    if len(selected) != cap or len({r[3] for r in selected}) != cap or len({r[4] for r in selected}) != cap:
        raise ValueError("Selection is not exactly cap unique users and records")
    out.mkdir(parents=True)
    output = out / "records.jsonl"
    ratings, selected_history = Counter(), 0
    target_titles, target_identifying = 0, 0
    with source.open("rb") as f, output.open("wb") as writer:
        for _, source_index, source_offset, uid, record_id in selected:
            f.seek(source_offset)
            line = f.readline()
            row = json.loads(line)
            assert str(row["user_id"]) == uid and row["id"] == record_id
            assert all(h["timestamp"] < row["target"]["timestamp"] for h in row["history"])
            writer.write(line)  # byte-identical, including all untruncated history
            ratings[str(row["target"]["rating"])] += 1
            selected_history += len(row["history"])
            target_titles += bool(row["target"]["title"].strip())
            attrs = row["target"].get("attributes", {})
            target_identifying += bool(row["target"]["title"].strip() or any(attrs.get(k) for k in ("directors", "starring", "authors")))
    assert set(ratings.values()) == {per_rating}
    indices = out / "source_indices.json"
    dump(indices, [entry[1] for entry in selected])
    population = parent.get("population_audit", {})
    eligible = population.get("eligible_users")
    if eligible is None:
        # Google persists its original sequence population under candidates.
        candidates = parent.get("candidates", {})
        eligible = candidates.get("eligible_users", candidates.get("eligible_sequences"))
        if eligible is None and parent.get("actual_user_fraction"):
            eligible = round(count / parent["actual_user_fraction"])
    if not isinstance(eligible, int) or eligible < cap:
        raise ValueError("Cannot recover the audited original eligible-user denominator")
    manifest = {
        "schema_version": 1, "domain": domain, "rating_values": values,
        "n_records": cap, "selected_users": cap, "rating_counts": dict(sorted(ratings.items())),
        "eligible_users": eligible, "actual_eligible_user_fraction": cap / eligible,
        "selected_fraction": cap / eligible,
        "parent_balanced_records": count, "fraction_of_parent_balanced_records": cap / count,
        "parent_n_records": count,
        "parent_manifest_path": str(parent_path), "parent_manifest_sha256": marker_sha,
        "supersedes_twenty_percent_target": True,
        "selection_reason": "User explicitly replaced the earlier 20% target with at most 10000 samples per domain; exact balance retained.",
        "selection": {"cap_per_domain": cap, "each_actual_rating": per_rating, "seed": seed,
                      "rule": "Within each rating, natural parent history-length proportions via Hamilton quotas; lowest SHA256(seed NUL domain NUL user_id), no replacement",
                      "history_bins": ["1", "2-4", "5-9", "10-19", "20-49", "50-99", "100+"],
                      "parent_strata": {k: len(v) for k, v in sorted(groups.items())}, "selected_strata": quotas,
                      "output_order": "original parent source row order"},
        "parent_source": {"records_path": str(source), "records_sha256": source_hash.hexdigest(),
                          "manifest_path": str(parent_path), "manifest_sha256": marker_sha,
                          "complete_path": str(source.with_name("COMPLETE"))},
        "parent_manifest": parent,
        "history_preservation": "Every selected JSONL line is byte-identical to parent: all target/label/static attributes and complete non-token-truncated history retained.",
        "total_history_events": selected_history, "target_nonempty_titles": target_titles,
        "target_title_or_director_actor_author_count": target_identifying,
        "files": {"records.jsonl": {"sha256": sha(output), "rows": cap},
                  "source_indices.json": {"sha256": sha(indices), "rows": cap}},
        "builder_sha256": sha(Path(__file__)),
        "protocol_helper_sha256": sha(Path(__file__).with_name("rating_ood_common.py")),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    dump(out / "manifest.json", manifest)
    dump(out / "COMPLETE", {"manifest_sha256": sha(out / "manifest.json"), "n_records": cap})
    print(json.dumps({"domain": domain, "n_records": cap, "each_rating": per_rating, "eligible_users": eligible,
                      "actual_eligible_fraction": cap / eligible, "history_events": selected_history, "path": str(out)}), flush=True)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "data/processed/decider_rating_ood_capped10k_v1")
    p.add_argument("--cap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    manifests = [build(source, a.out, a.cap, a.seed) for source in SOURCES]
    dump(a.out / "manifest.json", {"n_records": sum(m["n_records"] for m in manifests),
         "supersedes_twenty_percent_target": True,
         "domains": {m["domain"]: {"n_records": m["n_records"], "manifest_sha256": sha(a.out / m["domain"] / "manifest.json")} for m in manifests}})
    dump(a.out / "COMPLETE", {"manifest_sha256": sha(a.out / "manifest.json"), "n_records": sum(m["n_records"] for m in manifests)})
