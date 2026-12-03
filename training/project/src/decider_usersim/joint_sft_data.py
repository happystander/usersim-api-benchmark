"""Immutable complete Stage1 + Stage2 native inputs for fresh joint SFT."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .data import TokenizedQuestions, sha256_file
from .stage3_data import KUAI_ACTIONS, distribution, inspect_source, verify_native_row

SCHEMA = "joint_sft_stage1_stage2_native_v1"
TRAIN_COUNTS = {"kuaisar": 100000, "mmlu": 10000, "movielens": 100000}
VALIDATION_COUNTS = {"kuaisar": 3000, "movielens": 1000}
REQUIRED_AUDIT = {"status": "PASS", "all_original_training_rows_preserved": True,
                  "original_validation_selection_byte_identical": True,
                  "train_validation_sample_overlap": 0, "train_validation_target_overlap": 0}


def verify_joint_row(row, item):
    verify_native_row(row, item)
    domain, action, k = row["domain"], row["action"], row["n_options"]
    meta = item["metadata"]
    if type(k) is not int or type(row["correct_index"]) is not int or not 0 <= row["correct_index"] < k:
        raise ValueError("Invalid joint SFT option count/label")
    if domain == "kuaisar":
        expected = 6 if action in ("watch_time", "watch_ratio") else 2
        if action not in KUAI_ACTIONS or k != expected or meta["option_names"] != list(range(k)):
            raise ValueError("Joint SFT KuaiSAR options changed")
        values = list(range(k))
    elif domain == "movielens":
        values = [i / 2 for i in range(1, 11)]
        if action != "rating" or k != 10 or meta["rating_values"] != values:
            raise ValueError("Joint SFT MovieLens options changed")
    elif domain == "mmlu":
        values = None
        if action != "mmlu_answer" or k != 4 or meta["option_names"] != list("ABCD"):
            raise ValueError("Joint SFT MMLU options changed")
    else:
        raise ValueError("Unknown joint SFT domain")
    if row["ordered"] is not (domain != "mmlu") or row.get("option_values") != values:
        raise ValueError("Joint SFT semantic option metadata changed")


class JointSFTDataset:
    def __init__(self, directory, split="train"):
        self.directory, self.split = Path(directory).resolve(), split
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        marker = json.loads((self.directory / "COMPLETE").read_text())
        if (split not in ("train", "validation") or self.manifest.get("schema") != SCHEMA
                or self.manifest.get("max_length") != 10000 or self.manifest.get("layout") != "plain"
                or marker.get("manifest_sha256") != sha256_file(self.directory / "manifest.json")):
            raise ValueError("Joint SFT manifest is not the approved sealed schema")
        spec = self.manifest["splits"][split]
        path = (self.directory / spec["file"]).resolve()
        if not path.is_relative_to(self.directory) or sha256_file(path) != spec["sha256"]:
            raise ValueError("Joint SFT selection file changed")
        with path.open() as stream:
            self.rows = [json.loads(line) for line in stream]
        if len(self.rows) != spec["n_questions"] or any(row["index"] != i for i, row in enumerate(self.rows)):
            raise ValueError("Joint SFT selection cardinality/index mismatch")
        self.sources = {}
        for source in self.manifest["sources"].values():
            path = Path(source["path"])
            if (sha256_file(path / "manifest.json") != source["manifest_sha256"]
                    or sha256_file(path / "COMPLETE") != source["complete_sha256"]):
                raise ValueError("Joint SFT native source seal changed")
            key = (str(path), source["split"])
            if key in self.sources:
                raise ValueError("Duplicated joint SFT source declaration")
            self.sources[key] = TokenizedQuestions(path, source["split"])
        self._lengths = np.asarray([r["sequence_length"] for r in self.rows], dtype=np.int64)

    @property
    def lengths(self):
        return self._lengths

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if not isinstance(index, (int, np.integer)):
            raise TypeError("Joint SFT row index must be an integer")
        row = self.rows[index]
        item = self.sources[(row["source_cache"], row["source_split"])][row["source_index"]]
        verify_joint_row(row, item)
        return item


def verify_joint_sft_dataset(directory, *, full_hashes=True):
    directory = Path(directory).resolve()
    datasets = {split: JointSFTDataset(directory, split) for split in ("train", "validation")}
    manifest = datasets["train"].manifest
    if len(datasets["train"]) != 210000 or len(datasets["validation"]) != 4000 or manifest["domain_counts"] != TRAIN_COUNTS:
        raise ValueError("Joint SFT requires all original 210000 train rows and fixed 4000 validation rows")
    if sha256_file(directory / "data_audit.json") != manifest["data_audit_sha256"]:
        raise ValueError("Joint SFT data audit changed")
    audit = json.loads((directory / "data_audit.json").read_text())
    for key, expected in REQUIRED_AUDIT.items():
        if type(audit.get(key)) is not type(expected) or audit.get(key) != expected:
            raise ValueError("Joint SFT data audit failed: " + key)
    sources = {}
    for source in manifest["sources"].values():
        if inspect_source(source["path"], source["split"], full_hashes=full_hashes) != source:
            raise ValueError("Joint SFT original native source changed")
        if (source["tokenizer_files_sha256"] != manifest["tokenizer_files_sha256"]
                or source["pad_token_id"] != manifest["pad_token_id"]):
            raise ValueError("Joint SFT original native tokenizers differ")
        sources[(source["path"], source["split"])] = source
    identities, targets, coverage = set(), {}, defaultdict(set)
    for split, dataset in datasets.items():
        counts = dict(Counter(row["domain"] for row in dataset.rows))
        if counts != (TRAIN_COUNTS if split == "train" else VALIDATION_COUNTS):
            raise ValueError("Joint SFT domain cardinality changed")
        if distribution(dataset.rows) != manifest["splits"][split]["distribution"]:
            raise ValueError("Joint SFT original distribution changed")
        targets[split] = set()
        for i, row in enumerate(dataset.rows):
            key = (row["source_cache"], row["source_split"])
            source = sources.get(key)
            if (source is None or row["source_split"] != split or row["source_sha"] != source["manifest_sha256"]
                    or type(row["source_index"]) is not int or not 0 <= row["source_index"] < source["n_questions"]):
                raise ValueError("Joint SFT native source mapping changed")
            if row["sample_id"] in identities or row["source_index"] in coverage[key]:
                raise ValueError("Joint SFT duplicated input or split leakage")
            identities.add(row["sample_id"]); coverage[key].add(row["source_index"])
            if row.get("event_id") is None:
                raise ValueError("Joint SFT original target identity is required")
            targets[split].add((row["domain"], str(row["event_id"])))
            dataset[i]
    for key, source in sources.items():
        if key[1] == "train" and coverage[key] != set(range(source["n_questions"])):
            raise ValueError("Joint SFT omitted or replaced original training rows")
    if targets["train"] & targets["validation"]:
        raise ValueError("Joint SFT target overlaps fixed validation")
    return {"status": "PASS", "manifest_sha256": sha256_file(directory / "manifest.json"),
            "train_rows": 210000, "validation_rows": 4000, "domain_counts": TRAIN_COUNTS,
            "source_file_hashes_verified": full_hashes, "all_selected_native_tokens_verified": True,
            "all_original_training_rows_preserved": True, "train_validation_sample_overlap": 0,
            "train_validation_target_overlap": 0, "history_policy": "Original native inputs retained without new history filtering"}
