"""Immutable Stage3 selections over the original Stage1/Stage2 native caches.

No prompts, options, labels or token sequences are regenerated. MMLU answers
are nominal choices; recommendation labels are canonical ordered levels.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import TokenizedQuestions, sha256_file

SCHEMA = "stage3_original_native_balanced_selection_v1"
KUAI_ACTIONS = ("click", "like", "follow", "share", "complete_view", "short_view",
                "over_duration", "long_view", "watch_time", "watch_ratio")
TRAIN_QUOTAS = {**{("kuaisar", action): 900 for action in KUAI_ACTIONS},
                ("movielens", "rating"): 9000, ("mmlu", "mmlu_answer"): 2000}
VALIDATION_QUOTAS = {**{("kuaisar", action): 300 for action in KUAI_ACTIONS},
                     ("movielens", "rating"): 1000}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False) + "\n", encoding="utf-8")


def input_sha256(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()


def priority(seed, purpose, sample_id):
    return hashlib.sha256(f"{seed}\0{purpose}\0{sample_id}".encode()).hexdigest()


def select_balanced(records, quotas, *, seed, purpose):
    """Deterministic no-replacement class quotas, followed by a mixed shuffle.

    Class counts differ by at most one if a requested total is indivisible.
    Repeated example identity is rejected instead of silently oversampling.
    """
    pools = defaultdict(lambda: defaultdict(list))
    n_options, seen = {}, set()
    for row in records:
        sid = row["sample_id"]
        if sid in seen:
            raise ValueError(f"Duplicate source sample identity: {sid}")
        seen.add(sid)
        key = (row["domain"], row["action"])
        if key not in quotas:
            continue
        n = row["n_options"]
        if type(n) is not int or n < 2 or not 0 <= row["correct_index"] < n:
            raise ValueError("Invalid source option count or label")
        if key in n_options and n_options[key] != n:
            raise ValueError(f"Mixed option counts within task: {key}")
        n_options[key] = n
        pools[key][row["correct_index"]].append(row)
    chosen = []
    for key, total in sorted(quotas.items()):
        if key not in pools or type(total) is not int or total < 1:
            raise ValueError(f"Missing requested task or invalid quota: {key}")
        n = n_options[key]
        for label in range(n):
            count = total // n + int(label < total % n)
            pool = sorted(pools[key][label],
                          key=lambda row: priority(seed, purpose + "/select", row["sample_id"]))
            if len(pool) < count:
                raise ValueError(f"Insufficient unique source rows for {key}/{label}: {len(pool)} < {count}")
            chosen.extend(pool[:count])
    chosen.sort(key=lambda row: priority(seed, purpose + "/shuffle", row["sample_id"]))
    return [{**row, "index": index} for index, row in enumerate(chosen)]


def inspect_source(directory, split, *, full_hashes=True):
    directory = Path(directory).resolve()
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    marker = json.loads((directory / "COMPLETE").read_text())
    digest = sha256_file(manifest_path)
    if marker.get("manifest_sha256") != digest:
        raise ValueError(f"Source manifest seal mismatch: {directory}")
    if manifest.get("max_length", 10001) > 10000 or manifest.get("layout") != "plain":
        raise ValueError("Source cache is not the approved <=10000-token plain layout")
    spec = manifest["splits"][split]
    expected = {"tokens", "token_offsets", "lengths", "slots", "golds", "nopts",
                "metadata", "metadata_offsets"}
    if set(spec["files"]) != expected:
        raise ValueError("Source native cache format changed")
    files = {}
    for name, entry in spec["files"].items():
        path = (directory / entry["file"]).resolve()
        if not path.is_relative_to(directory) or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Source cache path/size mismatch: {path}")
        if full_hashes and sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Source cache checksum mismatch: {path}")
        files[name] = entry
    return {"path": str(directory), "split": split, "manifest_sha256": digest,
            "complete_sha256": sha256_file(directory / "COMPLETE"),
            "n_questions": spec["n_questions"], "files": files,
            "tokenizer_files_sha256": manifest["tokenizer_files_sha256"],
            "pad_token_id": manifest["pad_token_id"], "max_length": manifest["max_length"]}


def source_records(source):
    """Read compact identities alongside the source label arrays, not prompts."""
    directory = Path(source["path"])
    files = source["files"]
    arrays = {name: np.load(directory / files[name]["file"], mmap_mode="r")
              for name in ("lengths", "golds", "nopts")}
    result = []
    seen = set()
    with (directory / files["metadata"]["file"]).open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            original = json.loads(line)
            meta = original["metadata"]
            sid, domain, action = original["ex_id"], meta["domain"], original["task"]
            if sid in seen:
                raise ValueError(f"Duplicate source row: {sid}")
            seen.add(sid)
            n, gold = int(arrays["nopts"][index]), int(arrays["golds"][index])
            if (meta["label"] != gold or not 0 <= gold < n
                    or not 0 < int(arrays["lengths"][index]) <= 10000):
                raise ValueError(f"Invalid native row: {sid}")
            if domain == "kuaisar":
                if action not in KUAI_ACTIONS or n != (6 if action in ("watch_time", "watch_ratio") else 2):
                    raise ValueError(f"Unknown KuaiSAR action/options: {sid}")
                if list(meta["option_names"]) != list(range(n)):
                    raise ValueError("KuaiSAR options are not in canonical level order")
                event_id = str(meta["event_id"])
                cutoff = meta.get("target_time_ms")
                values = list(range(n))
            elif domain == "movielens":
                values = [value / 2 for value in range(1, 11)]
                if action != "rating" or n != 10 or meta["rating_values"] != values:
                    raise ValueError("MovieLens rating ordering changed")
                event_id = str(meta["target_source_row"])
                cutoff = meta.get("target_timestamp")
            elif domain == "mmlu":
                if action != "mmlu_answer" or n != 4 or meta["option_names"] != ["A", "B", "C", "D"]:
                    raise ValueError("MMLU option mapping changed")
                event_id = meta["content_sha256"]
                cutoff, values = None, None
            else:
                raise ValueError(f"Unknown native domain: {domain}")
            result.append({"sample_id": sid, "domain": domain, "action": action,
                           "source_cache": str(directory), "source_split": source["split"],
                           "source_index": index, "source_sha": source["manifest_sha256"],
                           "n_options": n, "correct_index": gold, "ordered": domain != "mmlu",
                           "option_values": values, "sequence_length": int(arrays["lengths"][index]),
                           "user_id": meta.get("user_id"), "event_id": event_id,
                           "target_cutoff": cutoff, "metadata_split": meta.get("split"),
                           "history_count": meta.get("source_history_count", meta.get("history_count")),
                           "history_kept_count": meta.get("history_kept_count")})
    if len(result) != source["n_questions"] or any(len(array) != len(result) for array in arrays.values()):
        raise ValueError("Source metadata/array cardinality mismatch")
    return result


def distribution(rows):
    counts = defaultdict(Counter)
    nopts = {}
    for row in rows:
        key = row["domain"] + "/" + row["action"]
        counts[key][row["correct_index"]] += 1
        nopts[key] = row["n_options"]
    return {key: {"n": sum(value.values()), "n_options": nopts[key],
                  "class_counts": [value[i] for i in range(nopts[key])]}
            for key, value in sorted(counts.items())}


def leakage_audit(train, validation, original_train, original_validation):
    def identities(rows, domain, name):
        return {str(row[name]) for row in rows if row["domain"] == domain and row[name] is not None}
    sample_overlap = {row["sample_id"] for row in train} & {row["sample_id"] for row in validation}
    if sample_overlap:
        raise ValueError("Stage3 train/validation sample overlap")
    result = {"sample_overlap": 0, "domains": {}}
    for domain in ("kuaisar", "movielens"):
        event_overlap = identities(train, domain, "event_id") & identities(validation, domain, "event_id")
        users = identities(train, domain, "user_id") & identities(validation, domain, "user_id")
        original_users = (identities(original_train, domain, "user_id")
                          & identities(original_validation, domain, "user_id"))
        if event_overlap or not users <= original_users or domain == "movielens" and users:
            raise ValueError(f"New split leakage in {domain}")
        train_times = [row["target_cutoff"] for row in train if row["domain"] == domain]
        validation_times = [row["target_cutoff"] for row in validation if row["domain"] == domain]
        result["domains"][domain] = {
            "target_event_overlap": 0, "user_overlap": len(users),
            "original_full_source_user_overlap": len(original_users), "new_user_overlap": 0,
            "train_max_target_cutoff": max(train_times),
            "validation_min_target_cutoff": min(validation_times),
            "all_train_targets_before_validation": max(train_times) < min(validation_times),
            "split_policy": ("Original temporal split; known-user overlap is retained and disclosed"
                             if domain == "kuaisar" else "Original disjoint-user split")}
    return result


def verify_native_row(row, item):
    if (item["ex_id"] != row["sample_id"] or item["task"] != row["action"]
            or item["metadata"]["domain"] != row["domain"]
            or item["golds"] != [row["correct_index"]]
            or item["nopts"] != [row["n_options"]]
            or len(item["ids"]) != row["sequence_length"]
            or not 0 < len(item["ids"]) <= 10000
            or item["slots"] != [len(item["ids"]) - 1]
            or input_sha256(item["ids"]) != row["student_input_sha256"]):
        raise ValueError(f"Stage3 selected native item changed: {row['sample_id']}")


class Stage3Dataset:
    """Selection wrapper returning original native rows with Stage3 metadata."""

    def __init__(self, data_dir, split="train"):
        self.directory = Path(data_dir).resolve()
        self.split = split
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        marker = json.loads((self.directory / "COMPLETE").read_text())
        if (self.manifest.get("schema") != SCHEMA
                or marker.get("manifest_sha256") != sha256_file(self.directory / "manifest.json")):
            raise ValueError("Stage3 manifest is not sealed")
        spec = self.manifest["splits"][split]
        path = self.directory / spec["file"]
        if not path.resolve().is_relative_to(self.directory) or sha256_file(path) != spec["sha256"]:
            raise ValueError("Stage3 selection file changed")
        self.rows = [json.loads(line) for line in path.open(encoding="utf-8")]
        if len(self.rows) != spec["n_questions"] or any(row["index"] != i for i, row in enumerate(self.rows)):
            raise ValueError("Stage3 selection cardinality/index mismatch")
        self.sources = {}
        for source in self.manifest["sources"].values():
            directory = Path(source["path"])
            if (sha256_file(directory / "manifest.json") != source["manifest_sha256"]
                    or sha256_file(directory / "COMPLETE") != source["complete_sha256"]):
                raise ValueError("Stage3 source manifest identity changed")
            self.sources[(str(directory), source["split"])] = TokenizedQuestions(directory, source["split"])
        self._lengths = np.asarray([row["sequence_length"] for row in self.rows], dtype=np.int64)

    @property
    def lengths(self):
        return self._lengths

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if not isinstance(index, (int, np.integer)):
            raise TypeError("Stage3 row index must be an integer")
        row = self.rows[index]
        item = self.sources[(row["source_cache"], row["source_split"])][row["source_index"]]
        verify_native_row(row, item)
        item["metadata"] = {**item["metadata"], "stage3_row_id": row["index"],
                            "stage3_ordered": row["ordered"], "stage3_domain": row["domain"],
                            "stage3_action": row["action"]}
        item["stage3_row_id"] = row["index"]
        return item


def verify_stage3_dataset(data_dir, *, full_hashes=True):
    directory = Path(data_dir).resolve()
    datasets = {split: Stage3Dataset(directory, split) for split in ("train", "validation")}
    manifest = datasets["train"].manifest
    if (len(datasets["train"]) != 20000 or len(datasets["validation"]) != 4000
            or manifest["domain_counts"] != {"kuaisar": 9000, "movielens": 9000, "mmlu": 2000}):
        raise ValueError("Stage3 authorized mixture changed")
    if sha256_file(directory / "data_audit.json") != manifest["data_audit_sha256"]:
        raise ValueError("Stage3 audit changed")
    for source in manifest["sources"].values():
        current = inspect_source(source["path"], source["split"], full_hashes=full_hashes)
        if current != source:
            raise ValueError("Stage3 source identity changed")
    all_ids = set()
    for split, dataset in datasets.items():
        if distribution(dataset.rows) != manifest["splits"][split]["distribution"]:
            raise ValueError("Stage3 distribution changed")
        expected = TRAIN_QUOTAS if split == "train" else VALIDATION_QUOTAS
        for key, count in expected.items():
            dist = distribution(dataset.rows)["/".join(key)]
            if dist["n"] != count or max(dist["class_counts"]) - min(dist["class_counts"]) > 1:
                raise ValueError("Stage3 task/option balance changed")
        for index, row in enumerate(dataset.rows):
            if row["sample_id"] in all_ids:
                raise ValueError("Stage3 duplicate sample or cross-split leakage")
            all_ids.add(row["sample_id"])
            expected_source_split = "train" if split == "train" else "validation"
            if row["source_split"] != expected_source_split or row["ordered"] != (row["domain"] != "mmlu"):
                raise ValueError("Stage3 row split/reward semantics changed")
            dataset[index]
    return {"status": "PASS", "manifest_sha256": sha256_file(directory / "manifest.json"),
            "train_rows": len(datasets["train"]), "validation_rows": len(datasets["validation"]),
            "source_file_hashes_verified": full_hashes, "all_selected_native_tokens_verified": True}


def prepare_stage3(output, stage1, stage2, kuai_validation, *, seed=20261005, progress=None):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Stage3 output already exists; immutable selections are never overwritten")
    source_args = {"stage1_train": (stage1, "train"), "stage2_train": (stage2, "train"),
                   "kuaisar_validation": (kuai_validation, "validation"),
                   "movielens_validation": (stage2, "validation")}
    sources, records = {}, {}
    for name, (directory, split) in source_args.items():
        sources[name] = inspect_source(directory, split, full_hashes=True)
        records[name] = source_records(sources[name])
        if progress:
            progress({"event": "source_verified", "source": name, "n": len(records[name])})
    first = sources["stage1_train"]
    if any(source["tokenizer_files_sha256"] != first["tokenizer_files_sha256"]
           or source["pad_token_id"] != first["pad_token_id"] for source in sources.values()):
        raise ValueError("Stage1/Stage2 tokenizers differ")
    original_train = records["stage1_train"] + records["stage2_train"]
    original_validation = records["kuaisar_validation"] + records["movielens_validation"]
    train = select_balanced(original_train, TRAIN_QUOTAS, seed=seed, purpose="train")
    validation = select_balanced(original_validation, VALIDATION_QUOTAS, seed=seed, purpose="validation")
    audit = leakage_audit(train, validation, original_train, original_validation)
    caches = {(source["path"], source["split"]): TokenizedQuestions(source["path"], source["split"])
              for source in sources.values()}
    splits = {}
    output.mkdir(parents=True)
    for split, rows in (("train", train), ("validation", validation)):
        path = output / f"{split}_selection.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                item = caches[(row["source_cache"], row["source_split"])][row["source_index"]]
                row["student_input_sha256"] = input_sha256(item["ids"])
                verify_native_row(row, item)
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
        lengths = np.asarray([row["sequence_length"] for row in rows])
        splits[split] = {"file": path.name, "sha256": sha256_file(path), "n_questions": len(rows),
                         "distribution": distribution(rows), "sequence_length": {
                             "min": int(lengths.min()), "max": int(lengths.max()),
                             "mean": float(lengths.mean()), "median": float(np.median(lengths))}}
        if progress:
            progress({"event": "selection_written", "split": split, "n": len(rows)})
    audit.update(status="PASS", source_files_fully_sha256_verified=True,
                 selected_tokens_identical_to_original=True, no_replacement=True,
                 training_only_from_original_train=True, heldout_only_from_original_validation=True,
                 mmlu_validation="Not available in original Stage1; no training/test substitution",
                 validation_policy="Fixed balanced 4000 from original 29996 heldout questions for repeated monitoring; full sources retained",
                 inherited_history_policy="Original native context preserved; no additional history filter or prompt truncation")
    write_json(output / "data_audit.json", audit)
    manifest = {"schema": SCHEMA, "created_at": datetime.now(timezone.utc).isoformat(),
                "seed": seed, "max_length": 10000, "layout": "plain",
                "pad_token_id": first["pad_token_id"],
                "tokenizer_files_sha256": first["tokenizer_files_sha256"],
                "domain_counts": dict(Counter(row["domain"] for row in train)),
                "selection": "Seeded SHA256 priorities within each task/GT stratum, without replacement; separate seeded mixed ordering",
                "reward_semantics": {"ordered": "1 - abs(option_index - gold_index)/(K - 1)",
                                     "nominal_mmlu": "1 if option_index == gold_index else 0",
                                     "kuaisar_ordinal": "Ordered bin ranks, not physical time or ratio distance"},
                "sources": sources, "splits": splits,
                "data_audit_sha256": sha256_file(output / "data_audit.json"),
                "code_sha256": {"src/decider_usersim/stage3_data.py": sha256_file(Path(__file__))}}
    write_json(output / "manifest.json", manifest)
    write_json(output / "COMPLETE", {"manifest_sha256": sha256_file(output / "manifest.json")})
    return verify_stage3_dataset(output, full_hashes=False)
