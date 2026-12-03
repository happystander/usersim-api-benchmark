"""Reproducible chronological frozen-history pilot on actual random exposures."""
import _bootstrap
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from laya_usersim.schema import BINARY, ORDINAL, labels_from_row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/raw/KuaiRand-Pure/data")
    p.add_argument("--captions", default="data/raw/captions_prefix.csv")
    p.add_argument("--out", default="data/processed/kuairand_pilot")
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--rare-per-class", type=int, default=24)
    p.add_argument("--history", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    base = Path(a.data)
    features = pd.read_csv(base / "video_features_basic_pure.csv")
    captions = pd.read_csv(a.captions).fillna({"caption": "", "show_cover_text": ""})
    captions["duration"] = pd.to_numeric(captions["duration"], errors="coerce")
    if captions.final_video_id.duplicated().any():
        raise ValueError("Duplicate caption IDs")
    joined = features.merge(captions, left_on="video_id", right_on="final_video_id", how="left", validate="one_to_one")
    duration = joined[["video_duration", "duration"]].dropna()
    agreement = float(((duration.video_duration-duration.duration).abs()<1).mean())
    if agreement < 0.99 or joined.final_video_id.isna().any():
        raise ValueError(f"Unverified caption ID mapping: duration agreement={agreement}")
    items = {}
    for row in joined.to_dict("records"):
        vid = int(row["video_id"])
        duration_ms = row["video_duration"]
        items[vid] = {"video_id": vid, "title": str(row["show_cover_text"] or ""), "description": str(row["caption"] or ""), "duration_ms": float(duration_ms) if pd.notna(duration_ms) else None, "tag_ids": str(row["tag"]) if pd.notna(row["tag"]) else ""}
    columns = ["user_id", "video_id", "date", "time_ms", "tab", "is_rand", "duration_ms"] + [x[0] for x in BINARY.values() if not x[0].startswith("derived_")] + [x[0] for x in ORDINAL.values() if not x[0].startswith("derived_")]
    logs = []
    raw_counts = {}
    for f in sorted(base.glob("log*.csv")):
        frame = pd.read_csv(f, usecols=columns)
        raw_counts[f.name] = len(frame)
        logs.append(frame)
    all_logs = pd.concat(logs, ignore_index=True).sort_values(["time_ms", "user_id", "video_id"], kind="stable")
    valid_duration = (all_logs.duration_ms > 0) & (all_logs.play_time_ms >= 0)
    all_logs["derived_complete"] = (all_logs.play_time_ms >= all_logs.duration_ms).astype(float).where(valid_duration)
    all_logs["derived_short"] = (all_logs.play_time_ms < all_logs.duration_ms.clip(upper=3000)).astype(float).where(valid_duration)
    all_logs["derived_over_duration"] = (all_logs.play_time_ms > all_logs.duration_ms).astype(float).where(valid_duration)
    all_logs["derived_watch_ratio"] = (all_logs.play_time_ms/all_logs.duration_ms).where(valid_duration)
    all_logs["event_id"] = np.arange(len(all_logs))
    past = all_logs[all_logs.date < 20220429].copy()
    random_past = past[past.is_rand == 1]
    counts = past.groupby("user_id").size()
    eligible_users = counts[counts >= 5].index
    eligible = all_logs[(all_logs.date >= 20220430) & (all_logs.is_rand == 1) & all_logs.user_id.isin(eligible_users)]
    natural = eligible.sample(n=min(a.size, len(eligible)), random_state=a.seed).sort_values("event_id")
    remaining = eligible[~eligible.event_id.isin(natural.event_id)]
    challenge_parts = []
    for key, (column, _) in BINARY.items():
        for label in (0, 1):
            pool = remaining[remaining[column] == label]
            challenge_parts.append(pool.sample(n=min(a.rare_per_class, len(pool)), random_state=a.seed))
    challenge = pd.concat(challenge_parts).drop_duplicates("event_id").sort_values("event_id")
    calibration_pool = all_logs[(all_logs.date == 20220429) & (all_logs.is_rand == 1) & all_logs.user_id.isin(eligible_users)]
    calibration = calibration_pool.sample(n=min(256, len(calibration_pool)), random_state=a.seed).sort_values("event_id")
    selected_users = set(pd.concat([natural, challenge, calibration]).user_id)
    histories = {}
    for uid, group in past[past.user_id.isin(selected_users)].groupby("user_id", sort=False):
        hist = []
        for row in group.tail(a.history).to_dict("records"):
            feedback = {key: int(row[col]) for key, (col, _) in BINARY.items() if row[col] in (0, 1)}
            feedback.update({key + "_raw": float(row[col]) for key, (col, _, _) in ORDINAL.items() if pd.notna(row[col])})
            hist.append({"time_ms": int(row["time_ms"]), "item": items[int(row["video_id"])], "feedback": feedback})
        histories[int(uid)] = hist
    # Priors use only random exposures before cutoff, keeping exposure policy comparable.
    priors = {}
    for key, (col, _) in BINARY.items():
        valid = random_past[random_past[col].isin([0, 1])]
        g = (float(valid[col].sum())+0.5)/(len(valid)+1)
        priors[key] = {"global": g}
        for name, groupcol in [("user", "user_id"), ("item", "video_id"), ("tab", "tab")]:
            agg = valid.groupby(groupcol)[col].agg(["sum", "count"])
            priors[key][name] = ((agg["sum"] + 20*g)/(agg["count"]+20)).to_dict()
    ordinal_priors = {}
    for key, (col, boundaries, rubric) in ORDINAL.items():
        from laya_usersim.schema import bin_value
        bins = random_past[col].map(lambda value: bin_value(value, boundaries)).dropna().astype(int)
        freq = np.bincount(bins, minlength=len(rubric)) + 0.5
        ordinal_priors[key] = (freq/freq.sum()).tolist()

    def export(frame, name):
        with (out / (name+".jsonl")).open("w") as f:
            for row in frame.to_dict("records"):
                uid, vid = int(row["user_id"]), int(row["video_id"])
                ex = {"event_id": int(row["event_id"]), "user_id": uid, "time_ms": int(row["time_ms"]), "date": int(row["date"]), "tab": int(row["tab"]), "candidate": items[vid], "history": histories[uid], "labels": labels_from_row(row), "baselines": {"global": {}, "user": {}, "item": {}, "tab": {}, "user_item": {}}}
                for key, prior in priors.items():
                    probs = {"global": prior["global"], "user": prior["user"].get(uid, prior["global"]), "item": prior["item"].get(vid, prior["global"]), "tab": prior["tab"].get(int(row["tab"]), prior["global"])}
                    probs["user_item"] = 0.5*(probs["user"]+probs["item"])
                    for method, prob in probs.items(): ex["baselines"][method][key] = float(prob)
                ex["ordinal_baseline"] = ordinal_priors
                f.write(json.dumps(ex, ensure_ascii=False, allow_nan=False)+"\n")
    for name, frame in [("test", natural), ("challenge", challenge), ("calibration", calibration)]: export(frame, name)
    manifest = {"seed": a.seed, "raw_counts": raw_counts, "history_cutoff_exclusive": 20220429, "calibration_date": 20220429, "test_start": 20220430, "history_count": len(past), "random_prior_count": len(random_past), "eligible_test_count": len(eligible), "test_size": len(natural), "challenge_size": len(challenge), "calibration_size": len(calibration), "history_max": a.history, "caption_coverage": float(joined.final_video_id.notna().mean()), "duration_join_pairs": len(duration), "duration_join_agreement": agreement, "natural_positives": {key:int(natural[col].sum()) for key,(col,_) in BINARY.items()}, "challenge_positives": {key:int(challenge[col].sum()) for key,(col,_) in BINARY.items()}, "limitations": ["Pure histories are incomplete and frozen before Apr 29, not full user trajectories", "English questions, original Chinese captions; no fabricated translations or video explanations", "Natural test sampling is label-independent; challenge selection is label-dependent, diagnostic only", "No monthly statistics or target feedback in model input; calibration split never used for zero-shot", "Baseline priors use the full pre-cutoff random log; Laya sees at most 64 mixed-policy history events", "Profile/comment dwell units unspecified by official field table; retain raw dataset units"]}
    manifest["files_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("*.jsonl")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__": main()
