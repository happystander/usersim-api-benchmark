"""Sealed additional-data Stage3 inputs with strict visible-history admission.

This module reads newly constructed native recommendation caches through an
immutable selection manifest. It never falls back to the old training pool.
The original fixed validation cohort may be retained for comparable monitoring.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np

from .data import TokenizedQuestions, sha256_file
from .stage3_data import KUAI_ACTIONS, distribution, inspect_source, verify_native_row

SCHEMA = "stage3_fresh_additional_balanced_histgt50_v1"
TRAIN_ROWS = 50000
MIN_VISIBLE_HISTORY = 51
REQUIRED_AUDIT = {
    "status": "PASS",
    "fresh_targets_excluded_from_prior_training": True,
    "strict_history_gt50": True,
    "target_exclusion_overlap": 0,
    "no_replacement": True,
    "validation_target_overlap": 0,
}


def verify_fresh_row(row, item):
    """Bind each recommendation's history guard to actual native metadata."""
    verify_native_row(row, item)
    domain, action, k = row["domain"], row["action"], row["n_options"]
    if type(k) is not int or not 0 <= row["correct_index"] < k:
        raise ValueError("Fresh Stage3 invalid option count or ground truth")
    if domain == "kuaisar":
        if action not in KUAI_ACTIONS or k != (6 if action in ("watch_time", "watch_ratio") else 2):
            raise ValueError("Fresh Stage3 unknown KuaiSAR task or option count")
        values = list(range(k))
        if item["metadata"].get("option_names") != values:
            raise ValueError("Fresh Stage3 native KuaiSAR option order changed")
    elif domain == "movielens":
        if action != "rating" or k != 10:
            raise ValueError("Fresh Stage3 MovieLens task or rating count changed")
        values = [value / 2 for value in range(1, 11)]
        if item["metadata"].get("rating_values") != values:
            raise ValueError("Fresh Stage3 native MovieLens rating order changed")
    elif domain == "mmlu":
        if action != "mmlu_answer" or k != 4 or row["ordered"] is not False or row.get("option_values") is not None:
            raise ValueError("Fresh Stage3 MMLU must use four nominal answers")
        if item["metadata"].get("option_names") != ["A", "B", "C", "D"]:
            raise ValueError("Fresh Stage3 native MMLU answer mapping changed")
        return
    else:
        raise ValueError("Fresh Stage3 unknown domain")
    if row["ordered"] is not True or row.get("option_values") != values:
        raise ValueError("Fresh Stage3 canonical ordered option mapping changed")
    kept = row.get("history_kept_count")
    actual_kept = item["metadata"].get("history_kept_count")
    if (type(kept) is not int or kept < MIN_VISIBLE_HISTORY
            or type(actual_kept) is not int or actual_kept != kept):
        raise ValueError("Fresh Stage3 training requires at least 51 actually visible history events")
    available = item["metadata"].get("source_history_count", item["metadata"].get("history_count"))
    if available is not None and (type(available) is not int or available < kept):
        raise ValueError("Fresh Stage3 visible history exceeds available history")


class Stage3FreshDataset:
    """Immutable merged view over fresh native caches and fixed validation."""

    def __init__(self, data_dir, split="train"):
        if split not in ("train", "validation"):
            raise ValueError("Fresh Stage3 only defines train and validation")
        self.directory = Path(data_dir).resolve()
        self.split = split
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        marker = json.loads((self.directory / "COMPLETE").read_text())
        if (self.manifest.get("schema") != SCHEMA
                or self.manifest.get("max_length") != 10000
                or self.manifest.get("layout") != "plain"
                or marker.get("manifest_sha256") != sha256_file(self.directory / "manifest.json")):
            raise ValueError("Fresh Stage3 manifest is not the approved sealed schema")
        spec = self.manifest["splits"][split]
        path = self.directory / spec["file"]
        if not path.resolve().is_relative_to(self.directory) or sha256_file(path) != spec["sha256"]:
            raise ValueError("Fresh Stage3 selection file changed")
        with path.open(encoding="utf-8") as handle:
            self.rows = [json.loads(line) for line in handle]
        if len(self.rows) != spec["n_questions"] or any(row["index"] != i for i, row in enumerate(self.rows)):
            raise ValueError("Fresh Stage3 selection cardinality/index mismatch")
        self.sources = {}
        for source in self.manifest["sources"].values():
            directory = Path(source["path"])
            if (sha256_file(directory / "manifest.json") != source["manifest_sha256"]
                    or sha256_file(directory / "COMPLETE") != source["complete_sha256"]):
                raise ValueError("Fresh Stage3 source manifest identity changed")
            key = (str(directory), source["split"])
            if key in self.sources:
                raise ValueError("Fresh Stage3 duplicated native source declaration")
            self.sources[key] = TokenizedQuestions(directory, source["split"])
        self._lengths = np.asarray([row["sequence_length"] for row in self.rows], dtype=np.int64)

    @property
    def lengths(self):
        return self._lengths

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if not isinstance(index, (int, np.integer)):
            raise TypeError("Fresh Stage3 row index must be an integer")
        row = self.rows[index]
        item = self.sources[(row["source_cache"], row["source_split"])][row["source_index"]]
        if self.split == "train":
            verify_fresh_row(row, item)
        else:
            verify_native_row(row, item)
        item["metadata"] = {**item["metadata"], "stage3_row_id": row["index"],
                            "stage3_ordered": row["ordered"], "stage3_domain": row["domain"],
                            "stage3_action": row["action"]}
        item["stage3_row_id"] = row["index"]
        return item


def verify_stage3_fresh_dataset(data_dir, *, full_hashes=True):
    """Fail closed on source drift, old-target admission, or history weakening."""
    directory = Path(data_dir).resolve()
    datasets = {split: Stage3FreshDataset(directory, split) for split in ("train", "validation")}
    manifest = datasets["train"].manifest
    if len(datasets["train"]) != TRAIN_ROWS or not len(datasets["validation"]):
        raise ValueError("Fresh Stage3 requires exactly 50000 train rows and held-out validation")
    if sha256_file(directory / "data_audit.json") != manifest["data_audit_sha256"]:
        raise ValueError("Fresh Stage3 audit changed")
    audit = json.loads((directory / "data_audit.json").read_text())
    for key, expected in REQUIRED_AUDIT.items():
        if type(audit.get(key)) is not type(expected) or audit.get(key) != expected:
            raise ValueError("Fresh Stage3 required audit failed: " + key)
    source_lookup = {}
    for source in manifest["sources"].values():
        if inspect_source(source["path"], source["split"], full_hashes=full_hashes) != source:
            raise ValueError("Fresh Stage3 source identity changed")
        if (source["tokenizer_files_sha256"] != manifest["tokenizer_files_sha256"]
                or source["pad_token_id"] != manifest["pad_token_id"]):
            raise ValueError("Fresh Stage3 sources disagree on tokenizer identity")
        source_lookup[(source["path"], source["split"])] = source
    actual_counts = dict(Counter(row["domain"] for row in datasets["train"].rows))
    if actual_counts != manifest["domain_counts"] or actual_counts != {
            "kuaisar": 22500, "movielens": 22500, "mmlu": 5000}:
        raise ValueError("Fresh Stage3 domain mixture differs from the approved 22500/22500/5000 recipe")
    expected_train_quotas = {**{"kuaisar/" + action: 2250 for action in KUAI_ACTIONS},
                             "movielens/rating": 22500, "mmlu/mmlu_answer": 5000}
    expected_validation_quotas = {**{"kuaisar/" + action: 300 for action in KUAI_ACTIONS},
                                  "movielens/rating": 1000}
    if (manifest["training_quotas"] != expected_train_quotas
            or manifest["validation_quotas"] != expected_validation_quotas):
        raise ValueError("Fresh Stage3 per-task quotas differ from the approved recipe and fixed validation")
    all_ids, target_sets = set(), {}
    for split, dataset in datasets.items():
        actual = distribution(dataset.rows)
        if actual != manifest["splits"][split]["distribution"]:
            raise ValueError("Fresh Stage3 distribution changed")
        quotas = manifest["training_quotas" if split == "train" else "validation_quotas"]
        if set(actual) != set(quotas):
            raise ValueError("Fresh Stage3 tasks differ from the sealed quotas")
        for task, quota in quotas.items():
            dist = actual[task]
            if (type(quota) is not int or dist["n"] != quota
                    or min(dist["class_counts"]) < 1
                    or max(dist["class_counts"]) - min(dist["class_counts"]) > 1):
                raise ValueError("Fresh Stage3 per-task option balance changed")
        targets = set()
        for index, row in enumerate(dataset.rows):
            if row["sample_id"] in all_ids:
                raise ValueError("Fresh Stage3 duplicate sample or train/validation overlap")
            all_ids.add(row["sample_id"])
            source = source_lookup.get((row["source_cache"], row["source_split"]))
            if (source is None or row["source_sha"] != source["manifest_sha256"]
                    or row["source_split"] != split
                    or type(row["source_index"]) is not int
                    or not 0 <= row["source_index"] < source["n_questions"]
                    or row["ordered"] != (row["domain"] != "mmlu")):
                raise ValueError("Fresh Stage3 native source or reward semantics changed")
            if row.get("event_id") is None:
                raise ValueError("Fresh Stage3 source target identity is required")
            targets.add((row["domain"], str(row["event_id"])))
            dataset[index]
        target_sets[split] = targets
    if target_sets["train"] & target_sets["validation"]:
        raise ValueError("Fresh Stage3 target leakage into fixed validation")
    return {"status": "PASS", "manifest_sha256": sha256_file(directory / "manifest.json"),
            "train_rows": len(datasets["train"]), "validation_rows": len(datasets["validation"]),
            "domain_counts": actual_counts, "source_file_hashes_verified": full_hashes,
            "all_selected_native_tokens_verified": True, "strict_history_gt50_training": True,
            "fresh_targets_excluded_from_prior_training": True, "validation_target_overlap": 0}
