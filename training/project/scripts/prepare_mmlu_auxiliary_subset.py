#!/usr/bin/env python3
"""Freeze a deduplicated deterministic subset of official MMLU auxiliary_train.

Input is the pinned official all/auxiliary_train parquet and its download
manifest. No evaluation partition, tokenizer, model, or GPU is accessed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import unicodedata

import pyarrow.parquet as pq


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def normalize(text):
    # Preserve case: mathematical symbols and option text may be case sensitive.
    return " ".join(unicodedata.normalize("NFC", text).split())


def content_key(row):
    """Ignore option order and gold answer when detecting duplicate MCQs."""
    value = [normalize(row["question"]), sorted(normalize(choice) for choice in row["choices"])]
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def validate(row):
    if not isinstance(row.get("question"), str) or not row["question"].strip():
        return "empty_or_invalid_question"
    choices = row.get("choices")
    if not isinstance(choices, list) or len(choices) != 4:
        return "not_four_options"
    if any(not isinstance(choice, str) or not choice.strip() for choice in choices):
        return "empty_or_invalid_option"
    if type(row.get("answer")) is not int or not 0 <= row["answer"] < 4:
        return "invalid_answer_index"
    if len({normalize(choice) for choice in choices}) != 4:
        return "duplicate_option_text"
    return None


def build(raw, out, size=10000):
    raw, out = Path(raw), Path(out)
    if out.exists():
        raise FileExistsError(f"Immutable output already exists: {out}")
    manifest = json.loads((raw / "download_manifest.json").read_text(encoding="utf-8"))
    if (manifest["repo"], manifest["config"], manifest["split"]) != ("cais/mmlu", "all", "auxiliary_train"):
        raise ValueError("Only official cais/mmlu all auxiliary_train is allowed")
    source_file = next(item for item in manifest["files"] if item["filename"] == "all_auxiliary_train.parquet")
    if source_file["remote_path"] != "all/auxiliary_train-00000-of-00001.parquet":
        raise ValueError("Unexpected source path")
    path = raw / source_file["filename"]
    if digest(path) != source_file["sha256"]:
        raise ValueError("Source parquet does not match pinned download SHA256")
    table = pq.read_table(path)
    rows = table.to_pylist()
    raw_answers = Counter(row.get("answer") for row in rows)
    raw_subjects = Counter(row.get("subject") for row in rows)
    invalid = defaultdict(list)
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        issue = validate(row)
        if issue:
            invalid[issue].append(index)
            continue
        groups[content_key(row)].append(index)
    conflicts, redundant, retained = [], [], []
    duplicate_groups = 0
    for key, indices in groups.items():
        if len(indices) > 1:
            duplicate_groups += 1
        answers = {normalize(rows[index]["choices"][rows[index]["answer"]]) for index in indices}
        if len(answers) != 1:
            conflicts.extend(indices)
            continue
        retained.append(indices[0])
        redundant.extend(indices[1:])
    retained.sort()
    if not 0 < size <= len(retained):
        raise ValueError("Insufficient valid unique auxiliary training questions")
    # Empty subject remains an explicit empty value; do not infer a discipline.
    strata = defaultdict(list)
    for index in retained:
        subject = rows[index].get("subject") or ""
        strata[(subject, rows[index]["answer"])].append(index)
    ordered_strata = sorted(strata)
    quotas, remainders = {}, {}
    for key in ordered_strata:
        quotient, remainder = divmod(size * len(strata[key]), len(retained))
        quotas[key], remainders[key] = quotient, remainder
    additional = size - sum(quotas.values())
    for key in sorted(ordered_strata, key=lambda key: (-remainders[key], key))[:additional]:
        quotas[key] += 1
    salt = f"mmlu_auxiliary_10k_v1|{manifest['revision']}|"
    selected = []
    for key in ordered_strata:
        ordering = sorted(strata[key], key=lambda index: (
            hashlib.sha256((salt + content_key(rows[index])).encode()).digest(), index))
        selected.extend(ordering[:quotas[key]])
    selected.sort()
    if len(selected) != size or len(set(selected)) != size or len({content_key(rows[index]) for index in selected}) != size:
        raise ValueError("Selected row or content duplicates")
    out.mkdir(parents=True)
    records_path = out / "records.jsonl"
    with records_path.open("w", encoding="utf-8") as stream:
        for index in selected:
            row = rows[index]
            record = {"source_row_index": index, "question": row["question"], "choices": row["choices"],
                      "answer": row["answer"], "subject": row.get("subject", ""),
                      "source_dataset": "cais/mmlu", "source_config": "all", "source_split": "auxiliary_train",
                      "source_revision": manifest["revision"], "content_sha256": content_key(row)}
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    eligible_answers = Counter(rows[index]["answer"] for index in retained)
    selected_answers = Counter(rows[index]["answer"] for index in selected)
    selected_subjects = Counter(rows[index].get("subject", "") for index in selected)
    selection = {
        "dataset": "MMLU", "repo": "cais/mmlu", "config": "all", "split": "auxiliary_train",
        "version": "mmlu_auxiliary_10k_v1", "revision": manifest["revision"],
        "created_at": datetime.now(timezone.utc).isoformat(), "source_file": source_file,
        "download_manifest_sha256": digest(raw / "download_manifest.json"),
        "declared_license": manifest["license_as_declared_in_official_hub_card"],
        "official_sources": manifest["official_sources"],
        "source_rows": len(rows), "source_schema": str(table.schema),
        "source_subject_counts": dict(raw_subjects), "source_answer_counts": dict(sorted(raw_answers.items())),
        "invalid_rows": {key: len(indices) for key, indices in invalid.items()},
        "invalid_row_indices": dict(invalid), "duplicate_content_groups": duplicate_groups,
        "duplicate_redundant_rows_removed": len(redundant), "conflicting_duplicate_rows_removed": len(conflicts),
        "conflicting_duplicate_row_indices": sorted(conflicts), "eligible_unique_rows": len(retained),
        "eligible_answer_counts": dict(sorted(eligible_answers.items())), "size": size,
        "selected_answer_counts": dict(sorted(selected_answers.items())), "selected_subject_counts": dict(selected_subjects),
        "selected_source_row_indices": selected, "records_sha256": digest(records_path),
        "selected_content_unique": True, "all_selected_rows_valid": True,
        "selection_uses_rng": False, "method": "Natural subject/answer largest-remainder integer quotas; select by stable salted SHA256 content ordering within each stratum; no replacement.",
        "hash_salt": salt,
        "strata": [{"subject": key[0], "answer": key[1], "pool_count": len(strata[key]),
                    "expected": len(strata[key]) * size / len(retained), "selected": quotas[key]} for key in ordered_strata],
        "deduplication": "Unicode NFC and collapsed whitespace, preserving case; question plus sorted option texts. Ignore label and option order in duplicate identity. Remove all conflicting-gold groups; keep earliest source row for consistent duplicates. Original question/options/answer position preserved in export.",
        "source_code_sha256": digest(__file__),
        "limitations": [
            "Every auxiliary_train subject is empty in this pinned source, so no 57-subject matching is possible; subjects are not inferred.",
            "Official auxiliary_train aggregates auxiliary MCQs (the official card mentions ARC, MC_TEST, OBQA, RACE, etc.), but there is no per-row original-dataset field, so finer source proportions cannot be audited.",
            "Natural answer-position proportions refer to the validated deduplicated auxiliary pool; no forced equal A/B/C/D balancing or option permutation.",
            "No dev, validation, or test rows were loaded or selected. Cross-split near-duplicate overlap has not been audited.",
        ],
    }
    dump(out / "selection.json", selection)
    lines = ["# MMLU auxiliary_train 10k 子集", "",
             "来源：[官方 cais/mmlu](https://huggingface.co/datasets/cais/mmlu)，config=all，split=auxiliary_train。", "",
             f"固定 revision：`{manifest['revision']}`。官方 Hub card 声明许可证 MIT。只下载并选择辅助训练分区，未使用 dev/validation/test。", "",
             f"原始 {len(rows):,} 条，结构/内容检查排除 {sum(map(len, invalid.values())):,} 条，删除重复副本 {len(redundant):,} 条，删除冲突标签组内全部 {len(conflicts):,} 条；有效去重池 {len(retained):,} 条，选择 {size:,} 条。", "",
             "每题保留原始四选项次序和正确答案索引。按有效去重池的答案位置自然比例分配整数配额，再在层内按固定 SHA256 次序选取，不放回、不调用随机数、不强制四类相等。", "",
             "| 答案位置 | 原始数量 | 有效去重池 | 选中数量 | 子集比例 |", "|---|---:|---:|---:|---:|"]
    for answer in range(4):
        lines.append(f"| {'ABCD'[answer]} | {raw_answers[answer]:,} | {eligible_answers[answer]:,} | {selected_answers[answer]:,} | {selected_answers[answer] / size:.2%} |")
    lines += ["", "subject 字段在全部 99,842 条记录中均为空，未推断或伪造学科标签，因而不能声称匹配 MMLU 57 学科分布。官方辅助训练集本身来自多个选择题来源，但这里没有逐题来源字段，不能按 ARC/RACE 等进一步分层。", "",
              "去重规则：题干和选项做 NFC/空白规范化（区分大小写），选项排序后判断内容重复；答案不参与重复身份。等价题若正确选项文本冲突，删除整个组，否则保留最早源行。相同选项文本在一道题中重复的记录排除。导出保留源文本。", "",
              "校验通过：10,000 个不同源行及不同题目内容；非空题干；四个非空且不同选项；正确答案索引 0～3；来源全部 auxiliary_train。源 parquet SHA256 与官方 LFS SHA256 一致。", "",
              f"records.jsonl SHA256：`{selection['records_sha256']}`。完整审计、源行索引、配额和 provenance 见 selection.json。", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    dump(out / "COMPLETE", {"finished_at": datetime.now(timezone.utc).isoformat(),
                            "selection_sha256": digest(out / "selection.json"), "records_sha256": digest(records_path)})
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw/MMLU")
    parser.add_argument("--out", default="data/processed/mmlu_auxiliary_10k_v1")
    parser.add_argument("--size", type=int, default=10000)
    args = parser.parse_args()
    selection = build(args.raw, args.out, args.size)
    print(json.dumps({key: selection[key] for key in ["source_rows", "invalid_rows", "duplicate_content_groups",
          "duplicate_redundant_rows_removed", "conflicting_duplicate_rows_removed", "eligible_unique_rows",
          "size", "eligible_answer_counts", "selected_answer_counts", "records_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
