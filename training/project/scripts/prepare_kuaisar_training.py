"""Prepare a leakage-checked KuaiSAR recommendation stream for PackedQuestions.

Search result impressions are deliberately excluded: their click count is a
different target and the search session needs a different candidate context.
"""
import _bootstrap
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from laya_usersim.kuaisar_schema import BINARY, ORDINAL, QUESTIONS, SCHEMA


SPLIT_SPECS = {
    "train": (20230524, 20230607, None),
    "validation": (20230607, 20230608, 20230607),
    "calibration": (20230608, 20230609, 20230608),
    "test": (20230609, 20230611, 20230609),
}
BASE_COLUMNS = ["user_id", "item_id", "duration_ms", "playing_time", "timestamp",
                "forward", "like", "follow", "search", "click"]
INTEGER_PATTERN = re.compile(r"-?\d+")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def log(message):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), message, flush=True)


def derive_feedback(frame):
    """Return raw values and labels, preserving missing/invalid observations."""
    playing = frame.playing_time.to_numpy(dtype=np.float64)
    duration = frame.duration_ms.to_numpy(dtype=np.float64)
    valid_play = np.isfinite(playing) & (playing >= 0)
    valid_ratio = valid_play & np.isfinite(duration) & (duration > 0)
    derived = {
        "derived_complete": np.where(valid_ratio, playing >= duration, np.nan),
        "derived_short": np.where(valid_ratio, playing < np.minimum(3000, duration), np.nan),
        "derived_over_duration": np.where(valid_ratio, playing > duration, np.nan),
        "derived_long": np.where(valid_ratio, playing >= np.minimum(18000, duration), np.nan),
    }
    with np.errstate(invalid="ignore", divide="ignore"):
        derived["derived_watch_ratio"] = np.where(valid_ratio, playing / duration, np.nan)
    feedback = np.empty((len(frame), len(QUESTIONS)), dtype=np.float64)
    labels = np.full(feedback.shape, -1, dtype=np.int8)
    for j, key in enumerate(QUESTIONS):
        definition = BINARY.get(key, ORDINAL.get(key))
        column = definition[0]
        value = derived[column] if column in derived else frame[column].to_numpy(dtype=np.float64).copy()
        if key in BINARY:
            valid = np.isin(value, [0, 1])
            if key == "search_item_related":
                valid &= frame.search.to_numpy() == 1
            value[~valid] = np.nan
            labels[valid, j] = value[valid].astype(np.int8)
        else:
            valid = np.isfinite(value) & (value >= 0)
            value[~valid] = np.nan
            binned = 1 + np.searchsorted(np.asarray(ORDINAL[key][1][1:]), value[valid], side="right")
            binned[value[valid] == 0] = 0
            labels[valid, j] = binned.astype(np.int8)
        feedback[:, j] = value
    return feedback, labels


def clean_recommendations(frame):
    """Discard malformed keys and *all* copies of any duplicate exposure key."""
    frame = frame.rename(columns={"item_id": "video_id", "timestamp": "time_ms"})
    if "search_item_related" in frame and "search_photo_related" not in frame:
        frame = frame.rename(columns={"search_item_related": "search_photo_related"})
    valid_key = np.ones(len(frame), dtype=bool)
    for key in ["user_id", "video_id", "time_ms"]:
        values = frame[key].to_numpy(dtype=np.float64)
        valid_key &= np.isfinite(values) & (values >= 0) & (values == np.floor(values)) & (values < 2 ** 53)
    excluded_invalid = int((~valid_key).sum())
    frame = frame.loc[valid_key].copy()
    for key in ["user_id", "video_id", "time_ms"]:
        frame[key] = frame[key].astype(np.int64)
    duplicate = frame.duplicated(["user_id", "video_id", "time_ms"], keep=False)
    excluded_duplicates = int(duplicate.sum())
    duplicate_keys = int(frame.loc[duplicate, ["user_id", "video_id", "time_ms"]].drop_duplicates().shape[0])
    frame = frame.loc[~duplicate].sort_values(["user_id", "time_ms", "video_id"], kind="stable").reset_index(drop=True)
    # Date extraction uses integer epoch-day arithmetic in UTC+8 (no DST in 2023).
    days = ((frame.time_ms.to_numpy() + 8 * 3600 * 1000) // 86400000).astype("datetime64[D]")
    frame["date"] = np.char.replace(days.astype(str), "-", "").astype(np.int32)
    frame["tab"] = np.int8(0)
    return frame, {"excluded_invalid_event_key_rows": excluded_invalid,
                   "excluded_duplicate_event_rows": excluded_duplicates,
                   "excluded_duplicate_event_keys": duplicate_keys,
                   "duplicate_policy": "Remove all rows sharing (user_id,item_id,timestamp), including conflicting feedback."}


def make_targets(frame, history=64, min_history=5, split_specs=None):
    if history < min_history or min_history < 1:
        raise ValueError("history must be at least min_history >= 1")
    if len(frame) >= np.iinfo(np.int32).max:
        raise ValueError("Event indices exceed int32")
    split_specs = SPLIT_SPECS if split_specs is None else split_specs
    dates = frame.date.to_numpy()
    times = frame.time_ms.to_numpy()
    users = frame.user_id.to_numpy()
    boundaries = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1, len(frame)]
    buffers = {key: [] for key in split_specs}
    candidate_counts = {key: 0 for key in split_specs}
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        local_dates, local_times = dates[lo:hi], times[lo:hi]
        for split, (start, stop, cutoff) in split_specs.items():
            candidates = np.flatnonzero((local_dates >= start) & (local_dates < stop)) + lo
            candidate_counts[split] += len(candidates)
            if not len(candidates):
                continue
            if cutoff is None:
                ends = lo + np.searchsorted(local_times, times[candidates], side="left")
            else:
                ends = np.full(len(candidates), lo + np.searchsorted(local_dates, cutoff, side="left"), dtype=np.int64)
            good = ends - lo >= min_history
            candidates, ends = candidates[good], ends[good]
            if not len(candidates):
                continue
            starts = np.maximum(lo, ends - history)
            assert (times[ends - 1] < times[candidates]).all()
            assert (users[starts] == users[candidates]).all()
            if cutoff is not None:
                assert (dates[ends - 1] < cutoff).all()
            buffers[split].append(np.stack([candidates, starts, ends], axis=1).astype(np.int32))
    result = {}
    for split, parts in buffers.items():
        targets = np.concatenate(parts) if parts else np.empty((0, 3), dtype=np.int32)
        if len(targets):
            targets = targets[np.argsort(times[targets[:, 0]], kind="stable")]
        result[split] = targets
    return result, candidate_counts


def label_counts(labels):
    result = {}
    for j, key in enumerate(QUESTIONS):
        values = labels[:, j]
        valid = values >= 0
        counts = np.bincount(values[valid], minlength=2 if key in BINARY else len(ORDINAL[key][2])).tolist()
        result[key] = {"valid": int(valid.sum()), "missing": int((~valid).sum()),
                       "coverage": float(valid.mean()) if len(valid) else None, "class_counts": counts}
        if key in BINARY:
            result[key]["positive_rate"] = counts[1] / int(valid.sum()) if valid.any() else None
    return result


def text_value(value):
    return "" if pd.isna(value) else str(value).strip()


def item_record(row):
    item_id = int(row["item_id"])
    categories, categories_en = [], []
    for level in ["first", "second", "third", "fourth"]:
        category = text_value(row.get(level + "_level_category_name"))
        category_en = text_value(row.get(level + "_level_category_name_en"))
        if category and category not in ("空", "未知", "0"):
            categories.append(category)
        if category_en and category_en.lower() not in ("empty", "unknown", "0", "nan"):
            categories_en.append(category_en)
    caption = text_value(row.get("caption"))
    words = []
    for match in INTEGER_PATTERN.finditer(caption):
        words.append(int(match.group()))
        if len(words) == 32:
            break
    author = row.get("author_id")
    return {"video_id": item_id, "author_id": int(author) if pd.notna(author) else None,
            "item_type": text_value(row.get("item_type")),
            "category_path": " > ".join(categories), "category_path_en": " > ".join(categories_en),
            "caption_word_ids": words}


def write_items(path, out, referenced_ids, chunksize):
    """Stream only metadata needed by the recommendation stream to JSON."""
    referenced = set(map(int, referenced_ids))
    seen = set()
    rows, retained = 0, 0
    with (out / "items.json").open("w") as handle:
        handle.write("{")
        separator = ""
        for chunk in pd.read_csv(path, chunksize=chunksize):
            rows += len(chunk)
            selected = chunk.loc[chunk.item_id.isin(referenced)]
            for row in selected.to_dict("records"):
                item = item_record(row)
                item_id = item["video_id"]
                if item_id in seen:
                    raise ValueError(f"Duplicate item feature record: {item_id}")
                seen.add(item_id)
                handle.write(separator + json.dumps(str(item_id)) + ":" + json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
                separator = ",\n"
                retained += 1
            log(f"item metadata scanned={rows:,} retained={retained:,}")
        missing = sorted(referenced - seen)
        for item_id in missing:
            item = {"video_id": item_id, "metadata_missing": True}
            handle.write(separator + json.dumps(str(item_id)) + ":" + json.dumps(item, separators=(",", ":")))
            separator = ",\n"
        handle.write("}\n")
    return {"source_rows": rows, "referenced_items": len(referenced), "retained_feature_rows": retained,
            "missing_item_metadata": len(missing), "caption_limit_anonymized_word_ids": 32,
            "duration_source": "duration_ms.npy per exposure; never filled from later exposures"}


def write_pairs(path, targets, labels, chunk_size=250000):
    n_questions = sum(int((labels[part[:, 0]] >= 0).sum()) for part in np.array_split(targets, max(1, (len(targets) + chunk_size - 1) // chunk_size)))
    pairs = np.lib.format.open_memmap(path, mode="w+", dtype=np.int32, shape=(n_questions, 2))
    offset = 0
    for lo in range(0, len(targets), chunk_size):
        event_ids = targets[lo:lo + chunk_size, 0]
        rows, columns = np.nonzero(labels[event_ids] >= 0)
        pairs[offset:offset + len(rows), 0] = rows + lo
        pairs[offset:offset + len(rows), 1] = columns
        offset += len(rows)
    assert offset == n_questions
    pairs.flush()
    return n_questions


def write_report(out, manifest):
    lines = ["# KuaiSAR 推荐行为数据适配报告", "", "只使用 `rec_inter.csv` 推荐曝光；不将搜索结果曝光当作推荐行为标签。", "",
             "- 时间：北京时间；同一分发批次时间戳相同的曝光互不进入历史。",
             "- 训练历史为严格过去最多 64 条推荐曝光；验证、校准、测试历史分别冻结于各自分割开始前。",
             "- `click` 是官方业务定义的隐式反馈，不套用 KuaiRand 的 7 秒定义。",
             "- `search_item_related` 仅在 `search=1` 时可观测；其他情况缺失，不当作负例。",
             "- 完整/短/超时长/长观看均为播放时长派生指标；长观看阈值为 min(18秒, 视频时长)。",
             "- 无评论、不喜欢、主页停留等原始字段，因此不构造这些问题。",
             "- 标题只有匿名词 ID；保留最多 32 个 ID 和真实中英文类目，不还原或伪造文本。",
             "- 不使用用户活跃度、社交关系、上传时间等可能带来未来信息的快照字段。", "",
             f"原始推荐曝光：{manifest['source_files']['rec_inter.csv']['n']:,}；有效且去重后：{manifest['n_events']:,}。",
             f"排除无效曝光键 {manifest['excluded_invalid_event_key_rows']:,} 行；重复曝光键对应的全部 {manifest['excluded_duplicate_event_rows']:,} 行均排除。", "",
             "| 分割 | 曝光数 | 有效行为问题 | 起始日期 | 结束日期 | 历史截止（不含） |", "|---|---:|---:|---:|---:|---:|"]
    for split, info in manifest["splits"].items():
        lines.append(f"| {split} | {info['n_exposures']:,} | {info['n_questions']:,} | {info['date_min']} | {info['date_max']} | {info['history_cutoff_exclusive']} |")
    for split, counts in [("全量推荐流", manifest["all_event_labels"])] + [(name, info["labels"]) for name, info in manifest["splits"].items()]:
        lines += ["", "## " + split, "", "| 行为 | 有效数 | 缺失数 | 覆盖率 | 正例率/各类别计数 |", "|---|---:|---:|---:|---|"]
        for key, info in counts.items():
            coverage = "NA" if info["coverage"] is None else f"{info['coverage']:.4%}"
            rate = info.get("positive_rate")
            distribution = ("NA" if rate is None else f"{rate:.4%}") if key in BINARY else str(info["class_counts"])
            lines.append(f"| {key} | {info['valid']:,} | {info['missing']:,} | {coverage} | {distribution} |")
    lines += ["", "## 限制", ""] + ["- " + value for value in manifest["limitations"]]
    lines += ["", "官方字段说明：https://kuaisar.github.io/detailed_statistics.html", "", "完整来源 SHA256、字段定义及泄漏检查见 `manifest.json` 和 `schema.json`。", ""]
    (out / "REPORT.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/raw/KuaiSAR/KuaiSAR_v2")
    parser.add_argument("--out", default="data/processed/kuaisar_temporal_v1")
    parser.add_argument("--history", type=int, default=64)
    parser.add_argument("--min-history", type=int, default=5)
    parser.add_argument("--chunksize", type=int, default=200000)
    args = parser.parse_args()
    source, out = Path(args.source), Path(args.out)
    if out.exists():
        raise FileExistsError("Use a new output directory; refusing to overwrite an existing split")
    rec_path, item_path = source / "rec_inter.csv", source / "item_features.csv"
    header = list(pd.read_csv(rec_path, nrows=0).columns)
    related = "search_photo_related" if "search_photo_related" in header else "search_item_related"
    columns = BASE_COLUMNS + [related]
    missing = sorted(set(columns) - set(header))
    if missing:
        raise ValueError("Missing recommendation columns: " + str(missing))
    if not item_path.is_file():
        raise FileNotFoundError(item_path)
    out.mkdir(parents=True)
    (out / "PREPARING.json").write_text(json.dumps({"source": str(source.resolve()), "started_at": datetime.now(timezone.utc).isoformat()}, indent=2))
    log("Reading full recommendation stream")
    frame = pd.read_csv(rec_path, usecols=columns)
    raw_count = len(frame)
    frame, exclusion_info = clean_recommendations(frame)
    log(f"Events raw={raw_count:,} retained={len(frame):,}; deriving observable labels")
    feedback, labels = derive_feedback(frame)
    for key, dtype in [("user_id", np.int64), ("video_id", np.int64), ("time_ms", np.int64),
                       ("date", np.int32), ("tab", np.int8), ("duration_ms", np.float64)]:
        value = frame[key].to_numpy(dtype=dtype)
        if key == "duration_ms":
            value = value.copy()
            value[(~np.isfinite(value)) | (value <= 0)] = np.nan
        np.save(out / (key + ".npy"), value)
    np.save(out / "feedback.npy", feedback)
    np.save(out / "labels.npy", labels)
    del feedback
    log("Building strict temporal histories and splits")
    targets_by_split, candidate_counts = make_targets(frame, args.history, args.min_history)
    manifest = {"dataset": "KuaiSAR", "dataset_version": "v2", "schema_version": 1, "seed": 42,
                "created_at": datetime.now(timezone.utc).isoformat(), "source_directory": str(source.resolve()),
                "target_policy": "All observed recommendation exposures after warm-up; no class balancing; src_inter.csv excluded",
                "history_max": args.history, "min_history": args.min_history, "timestamp_timezone": "Asia/Shanghai",
                "timestamp_semantics": "Item distribution batch time in milliseconds, not actual playback completion time",
                "n_events": len(frame), "n_users": int(frame.user_id.nunique()), "n_items": int(frame.video_id.nunique()),
                "date_min": int(frame.date.min()), "date_max": int(frame.date.max()),
                "action_keys": list(QUESTIONS), "source_files": {}, "splits": {}, **exclusion_info,
                "all_event_labels": label_counts(labels),
                "limitations": [
                    "Recommendation stream only. Search-result exposures and query-conditioned ranking are not trained.",
                    "KuaiSAR users were selected for using both search and recommendation services; this is not an unbiased platform sample.",
                    "Click is business-defined implicit feedback; positive-rate changes are not directly comparable to KuaiRand click/valid-play.",
                    "Related-search is conditional on active search and missing otherwise; it is not an unconditional related-search event probability.",
                    "Playback duration proxies are correlated targets, not additional independent observed actions.",
                    "Histories use strictly earlier dispatch timestamps, but source lacks feedback completion timestamps; completion before next dispatch cannot be verified.",
                    "Held-out histories are frozen at each split start; prior splits may enter later split history, never within-split feedback.",
                    "Item captions are anonymized word IDs, not readable semantic text; only category names are readable content.",
                    "Item features have no version timestamps; category/author metadata are treated as static. No user-activity or social snapshots are used.",
                ]}
    dates, times = frame.date.to_numpy(), frame.time_ms.to_numpy()
    previous_max = None
    for split, targets in targets_by_split.items():
        if not len(targets):
            raise ValueError(f"Split {split} is empty with the configured 2023 dates/history requirements")
        np.save(out / (split + "_targets.npy"), targets)
        idx = targets[:, 0]
        n_questions = write_pairs(out / (split + "_pairs.npy"), targets, labels)
        counts = label_counts(labels[idx])
        assert sum(info["valid"] for info in counts.values()) == n_questions
        history_lengths = targets[:, 2] - targets[:, 1]
        manifest["splits"][split] = {
            "n_exposures": len(targets), "n_questions": n_questions,
            "n_users": int(frame.user_id.to_numpy()[idx].size and np.unique(frame.user_id.to_numpy()[idx]).size),
            "date_min": int(dates[idx].min()), "date_max": int(dates[idx].max()),
            "time_min": int(times[idx].min()), "time_max": int(times[idx].max()),
            "date_start_inclusive": SPLIT_SPECS[split][0], "date_stop_exclusive": SPLIT_SPECS[split][1],
            "history_cutoff_exclusive": SPLIT_SPECS[split][2],
            "candidate_exposures_before_history_filter": candidate_counts[split],
            "excluded_insufficient_history": candidate_counts[split] - len(targets),
            "history_length_min": int(history_lengths.min()), "history_length_max": int(history_lengths.max()),
            "history_length_mean": float(history_lengths.mean()), "labels": counts,
            "targets_sha256": sha256_file(out / (split + "_targets.npy")),
        }
        if previous_max is not None:
            assert previous_max < manifest["splits"][split]["time_min"]
        previous_max = manifest["splits"][split]["time_max"]
        log(f"{split}: exposures={len(targets):,} questions={n_questions:,}")
    # Nonoverlapping date intervals plus unique source event keys prove target disjointness.
    manifest["leakage_checks"] = {
        "duplicate_exposure_keys_removed": True, "same_user_history": True,
        "history_strictly_before_target_dispatch": True, "same_timestamp_peers_excluded": True,
        "heldout_history_before_split_start": True, "split_times_strictly_ordered": True,
        "split_targets_disjoint": True, "target_feedback_excluded_from_candidate_metadata": True,
        "feedback_completion_time_available": False,
    }
    log("Streaming item metadata")
    manifest["item_metadata"] = write_items(item_path, out, np.unique(frame.video_id), args.chunksize)
    log("Hashing original source files")
    manifest["source_files"]["rec_inter.csv"] = {"n": raw_count, "bytes": rec_path.stat().st_size, "sha256": sha256_file(rec_path), "columns": header}
    manifest["source_files"]["item_features.csv"] = {"n": manifest["item_metadata"]["source_rows"], "bytes": item_path.stat().st_size, "sha256": sha256_file(item_path)}
    (out / "schema.json").write_text(json.dumps(SCHEMA, ensure_ascii=False, indent=2) + "\n")
    (out / "questions.json").write_text(json.dumps(QUESTIONS, ensure_ascii=False, indent=2) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    write_report(out, manifest)
    (out / "PREPARING.json").unlink()
    (out / "COMPLETE").write_text(datetime.now(timezone.utc).isoformat() + "\n")
    log(f"Prepared complete KuaiSAR recommendation split: {out}")


if __name__ == "__main__":
    main()
