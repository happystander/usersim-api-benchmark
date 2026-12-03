#!/usr/bin/env python3
"""Export the fixed KuaiSAR protocol as Kev TypeSafe labelled requests."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kev_usersim.data import KuaiSARSource, iter_jsonl, selected_indices, sha256_file


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def reference_identities(path):
    result = {}
    for row in iter_jsonl(path):
        identity = (int(row["example_index"]), int(row["event_id"]), int(row["question_id"]))
        if identity in result:
            raise ValueError("Duplicate question identity in reference predictions")
        result[identity] = int(row["label"])
    return result


def export_split(source, split, indices, out, reference=None):
    final_path = out / f"{split}.jsonl"
    temporary_path = out / f"{split}.jsonl.tmp"
    digest = hashlib.sha256()
    offsets, events, histories = [], [], []
    counts = {key: Counter() for key in source.keys}
    users, observed = set(), {}
    total_questions = 0
    with temporary_path.open("wb") as stream:
        for row_number, index in enumerate(indices):
            request = source.request(split, int(index))
            meta = request["_meta"]
            offsets.append(stream.tell())
            events.append(meta["event_id"])
            histories.append(meta["history_count"])
            users.add(meta["user_id"])
            for key, question in request["questions"].items():
                label = int(question["label"])
                counts[key][label] += 1
                total_questions += 1
                if reference is not None:
                    identity = (meta["example_index"], meta["event_id"], meta["question_ids"][key])
                    if identity not in reference or reference[identity] != label:
                        raise ValueError(f"Reference validation identity/label mismatch: {identity}")
                    observed[identity] = label
            payload = (json.dumps(request, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
            stream.write(payload)
            digest.update(payload)
            if (row_number + 1) % 1000 == 0:
                print(json.dumps({"event": "export_progress", "split": split, "exposures": row_number + 1,
                                  "total": len(indices), "questions": total_questions}), flush=True)
    if reference is not None and observed != reference:
        raise ValueError("Exported validation does not contain exactly the reference questions")
    temporary_path.replace(final_path)
    np.save(out / f"{split}.offsets.npy", np.asarray(offsets, dtype=np.uint64))
    np.save(out / f"{split}_indices.npy", np.asarray(indices, dtype=np.int64))
    np.save(out / f"{split}_event_ids.npy", np.asarray(events, dtype=np.int64))
    labels = {}
    for key in source.keys:
        question = source.questions[key]
        size = 2 if question["type"] == "noul" else len(question["criteria"])
        valid = sum(counts[key].values())
        labels[key] = {"valid": valid, "missing": len(indices) - valid,
                       "class_counts": [counts[key][i] for i in range(size)]}
    return {"file": final_path.name, "sha256": digest.hexdigest(), "bytes": final_path.stat().st_size,
            "n_exposures": len(indices), "n_questions": total_questions, "n_users": len(users),
            "indices_sha256": sha256_file(out / f"{split}_indices.npy"),
            "event_ids_sha256": sha256_file(out / f"{split}_event_ids.npy"),
            "history_count_min": min(histories), "history_count_max": max(histories),
            "history_count_mean": float(np.mean(histories)), "labels": labels,
            "reference_identity_label_exact_match": True if reference is not None else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "data/processed/kuaisar_temporal_v1"))
    parser.add_argument("--selection", default=str(ROOT / "data/processed/kuaisar_train_10k_matched_v1"))
    parser.add_argument("--out", default=str(ROOT / "data/processed/kuaisar_kev_10k_v1"))
    parser.add_argument("--validation-reference", default=str(ROOT / "runs/kuaisar_rlcd_8k_10k_matched_gpu0_7_v1/validation_step_0000000_predictions.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-examples", type=int, default=2048)
    parser.add_argument("--calibration-examples", type=int, default=4096)
    parser.add_argument("--test-examples", type=int, default=20000)
    args = parser.parse_args()
    data, selection_dir, out = Path(args.data), Path(args.selection), Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to replace existing export: {out}; use a new version directory")
    selection = json.loads((selection_dir / "selection.json").read_text(encoding="utf-8"))
    source_manifest_hash = sha256_file(data / "manifest.json")
    fixed = np.load(selection_dir / "indices.npy", allow_pickle=False)
    fixed_indices_hash = hashlib.sha256(fixed.astype("<i8").tobytes()).hexdigest()
    if source_manifest_hash != selection["source_manifest_sha256"] or fixed_indices_hash != selection["indices_sha256"]:
        raise ValueError("Fixed selection provenance does not match source data")
    reference_path = Path(args.validation_reference) if args.validation_reference else None
    reference = reference_identities(reference_path) if reference_path else None
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "PREPARING.json", {"started_at": datetime.now(timezone.utc).isoformat(), "arguments": vars(args)})
    print(json.dumps({"event": "loading_metadata", "data": str(data)}), flush=True)
    source = KuaiSARSource(data)
    manifest = {
        "dataset": "KuaiSAR", "version": "kev_10k_v1", "format": "Kev TypeSafe labelled request JSONL",
        "created_at": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
        "source_directory": str(data.resolve()), "source_manifest_sha256": source_manifest_hash,
        "fixed_selection_directory": str(selection_dir.resolve()), "fixed_indices_sha256": fixed_indices_hash,
        "fixed_indices_file_sha256": sha256_file(selection_dir / "indices.npy"),
        "fixed_selection": selection, "action_keys": source.keys, "history_max": 64,
        "source_files": source.manifest.get("source_files", {}),
        "state_policy": "Candidate metadata first, then strictly earlier recommendation exposures, most recent first; target feedback never in state.",
        "context_policy": "Export retains all available history up to 64. Kev tokenizer budgets shared state against the longest full-exposure branch; max 8192 tokens per hybrid causal row at training/evaluation.",
        "label_policy": "All original valid labels retained; missing labels excluded rather than set negative. No resampling, no class balancing, no generated labels.",
        "heldout_selection": "Same sorted numpy.default_rng(seed).choice per split as the original protocol; no new draw or split policy.",
        "reference_validation": {"path": str(reference_path.resolve()), "sha256": sha256_file(reference_path), "n_questions": len(reference)} if reference_path else None,
        "leakage_checks": source.manifest["leakage_checks"], "limitations": source.manifest["limitations"], "splits": {},
        "export_code_sha256": {"scripts/prepare_kuaisar_kev.py": sha256_file(__file__),
                                "src/kev_usersim/data.py": sha256_file(ROOT / "src/kev_usersim/data.py")},
    }
    limits = {"train": len(fixed), "validation": args.validation_examples,
              "calibration": args.calibration_examples, "test": args.test_examples}
    seen_events = set()
    for split, count in limits.items():
        target_file = data / f"{split}_targets.npy"
        if sha256_file(target_file) != source.manifest["splits"][split]["targets_sha256"]:
            raise ValueError(f"Changed source target array: {split}")
        indices = selected_indices(len(source.targets[split]), count, args.seed, fixed if split == "train" else None)
        events = set(map(int, source.targets[split][indices, 0]))
        if len(events) != count or seen_events & events:
            raise ValueError("Duplicate target exposures or split overlap")
        seen_events.update(events)
        info = export_split(source, split, indices, out, reference if split == "validation" else None)
        manifest["splits"][split] = info
        print(json.dumps({"event": "split_complete", "split": split, "n_exposures": info["n_exposures"],
                          "n_questions": info["n_questions"], "sha256": info["sha256"]}), flush=True)
    if manifest["splits"]["train"]["n_questions"] != selection["selected_questions"]:
        raise ValueError("Training question count differs from fixed selection")
    for name in ("schema.json", "questions.json"):
        shutil.copyfile(data / name, out / name)
    write_json(out / "manifest.json", manifest)
    lines = ["# KuaiSAR → Kev 数据报告", "", "使用原有曝光和全部有效标签；仅转换模型输入格式。训练子集保持固定的分布匹配选择。", "",
             "| Split | 曝光 | 有效问题 | 用户 | 完整历史条数范围 |", "|---|---:|---:|---:|---:|"]
    for split, info in manifest["splits"].items():
        lines.append(f"| {split} | {info['n_exposures']:,} | {info['n_questions']:,} | {info['n_users']:,} | {info['history_count_min']}–{info['history_count_max']} |")
    lines += ["", "每条 JSONL 为一次曝光，含 state、questions 和 _meta。二分类标签为 bool，观看时长/比例为原 0–5 档位。所有行为共享用户历史，可以同时为正例；缺失问题不补负例。", "",
              "state 不含当前曝光标签；候选元数据在前，历史按时间从近到远。每条历史检查同用户、严格早于目标，验证/校准/测试历史严格早于对应 split 开始日。导出不按长度删除样本；训练时由 Kev tokenizer 在 8192 token 行预算内截断最旧历史。", "",
              f"验证集与原 zero-shot 预测逐条核对 example_index/event_id/question_id/label：{'完全一致' if reference is not None else '未指定参照文件'}。", "",
              "| 训练标签 | 有效数 | 正例数（二分类）/各档计数 | 缺失数 |", "|---|---:|---|---:|"]
    for key, info in manifest["splits"]["train"]["labels"].items():
        count = str(info["class_counts"][1]) if len(info["class_counts"]) == 2 else ", ".join(map(str, info["class_counts"]))
        lines.append(f"| {key} | {info['valid']:,} | {count} | {info['missing']:,} |")
    lines += ["", "provenance、文件 SHA256、各 split 完整标签分布见 manifest.json。原始数据限制（匿名 caption ID、稀有相关搜索、缺少反馈完成时间等）全部保留，未用模型生成标签。", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(out / "COMPLETE", {"finished_at": datetime.now(timezone.utc).isoformat(), "manifest_sha256": sha256_file(out / "manifest.json")})
    (out / "PREPARING.json").unlink()
    print(json.dumps({"event": "complete", "out": str(out), "manifest_sha256": sha256_file(out / "manifest.json")}), flush=True)


if __name__ == "__main__":
    main()
