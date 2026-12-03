#!/usr/bin/env python3
"""Freeze official held-out MCQ splits for paired native Decider evaluation (CPU only)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
SPECS = {
    "mmlu": ("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", "all/test-00000-of-00001.parquet", "all", "test", 14042),
    "arc_challenge": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "ARC-Challenge/test-00000-of-00001.parquet", "ARC-Challenge", "test", 1172),
    "arc_easy": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "ARC-Easy/test-00000-of-00001.parquet", "ARC-Easy", "test", 2376),
    "hellaswag": ("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76", "data/validation-00000-of-00001.parquet", "default", "validation", 10042),
    "piqa": ("ybisk/piqa", "142c51238b3ca2bc61e9a075913871b8b600e8e1", "plain_text/validation/0000.parquet", "plain_text", "validation", 1838),
    "winogrande": ("allenai/winogrande", "01e74176c63542e6b0bcb004dcdea22d94fb67b5", "winogrande_xl/validation-00000-of-00001.parquet", "winogrande_xl", "validation", 1267),
}
INSTRUCTIONS = {
    "mmlu": "Which option is correct?",
    "arc_challenge": "Which option correctly answers the question?",
    "arc_easy": "Which option correctly answers the question?",
    "hellaswag": "Which ending is the most plausible continuation?",
    "piqa": "Which solution is the correct way to achieve the goal?",
    "winogrande": "Which option correctly fills the blank (_)?",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def fingerprints(question, options):
    q, opts = normalize(question), tuple(normalize(x) for x in options)
    return q, (q, opts), (q, tuple(sorted(opts)))


def training_index(path):
    indexes = [defaultdict(list), defaultdict(list), defaultdict(list)]
    count = 0
    with Path(path).open() as f:
        for line in f:
            r = json.loads(line)
            for index, key in zip(indexes, fingerprints(r["question"], r["choices"])):
                index[key].append(r["source_row_index"])
            count += 1
    if count != 10000:
        raise ValueError(f"Expected existing MMLU training subset of 10000, got {count}")
    return indexes


def adapt(name, r):
    if name == "mmlu":
        return r["question"], list(r["choices"]), int(r["answer"]), r["subject"]
    if name.startswith("arc_"):
        labels = [str(x) for x in r["choices"]["label"]]
        return r["question"], list(r["choices"]["text"]), labels.index(str(r["answerKey"])), "science"
    if name == "hellaswag":
        return r["ctx"], list(r["endings"]), int(r["label"]), r.get("activity_label", "")
    if name == "piqa":
        return r["goal"], [r["sol1"], r["sol2"]], int(r["label"]), ""
    if name == "winogrande":
        return r["sentence"], [r["option1"], r["option2"]], int(r["answer"]) - 1, ""
    raise ValueError(name)


def download(name, raw_root):
    import requests
    repo, revision, remote, config, split, expected = SPECS[name]
    dest = raw_root / name
    dest.mkdir(parents=True, exist_ok=True)
    info_path = dest / "source_info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
    else:
        response = requests.get(f"https://huggingface.co/api/datasets/{repo}/revision/{revision}", params={"blobs": "true"}, timeout=90)
        response.raise_for_status()
        info = response.json()
        write_json(info_path, info)
    if info["sha"] != revision:
        raise ValueError(f"Revision mismatch: {name}")
    sibling = next(x for x in info["siblings"] if x["rfilename"] == remote)
    path = dest / "source.parquet"
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{remote}?download=true"
    if not path.exists():
        with requests.get(url, stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            tmp = path.with_suffix(".download")
            with tmp.open("wb") as f:
                for chunk in response.iter_content(1024 * 1024):
                    f.write(chunk)
            tmp.replace(path)
    digest = sha256(path)
    lfs_sha = sibling.get("lfs", {}).get("sha256")
    if path.stat().st_size != sibling["size"]:
        raise ValueError(f"Source size mismatch: {name}")
    if lfs_sha:
        if digest != lfs_sha:
            raise ValueError(f"LFS checksum mismatch: {name}")
        verification = "official_lfs_sha256"
    else:
        content = path.read_bytes()
        git_sha = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        if git_sha != sibling["blobId"]:
            raise ValueError(f"Git blob checksum mismatch: {name}")
        verification = "official_git_blob_sha1"
    return path, {
        "dataset": repo, "revision": revision, "config": config, "split": split,
        "remote_path": remote, "url": url, "local_path": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size, "sha256": digest,
        "official_lfs_sha256": lfs_sha, "official_git_blob_sha1": sibling["blobId"],
        "upstream_checksum_verified": verification,
        "source_info_sha256": sha256(info_path),
        "license_as_declared_in_hub_card": info.get("cardData", {}).get("license", "unknown"),
        "revision_note": "Pinned official refs/convert/parquet commit" if name == "piqa" else "Pinned official dataset repository commit",
    }


def prepare(name, raw_root, out, train_path, indexes):
    import pyarrow.parquet as pq
    source_path, source = download(name, raw_root)
    rows = pq.read_table(source_path).to_pylist()
    expected = SPECS[name][-1]
    if len(rows) != expected:
        raise ValueError(f"{name}: expected {expected}, got {len(rows)}")
    dest = out / f"{name}.jsonl"
    tmp = dest.with_suffix(".jsonl.tmp")
    answers, subjects, noptions, overlaps = Counter(), Counter(), Counter(), Counter()
    seen, duplicate_ids, repeated_options = set(), [], []
    with tmp.open("w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            question, options, answer, subject = adapt(name, row)
            if not isinstance(question, str) or not question.strip() or len(options) < 2 or any(not isinstance(o, str) or not o.strip() for o in options) or not 0 <= answer < len(options):
                raise ValueError(f"{name}:{i}: invalid MCQ")
            keys = fingerprints(question, options)
            matches = [index.get(key, []) for index, key in zip(indexes, keys)]
            flags = {"overlap_with_auxiliary_train_10k": bool(matches[0]), "overlap_question_options_ordered": bool(matches[1]), "overlap_question_options_unordered": bool(matches[2])}
            record_id = f"{name}:{source['split']}:{i:06d}"
            if keys[1] in seen:
                duplicate_ids.append(record_id)
            seen.add(keys[1])
            if len(set(keys[1][1])) != len(options):
                repeated_options.append(record_id)
            metadata = dict(source_dataset=source["dataset"], source_revision=source["revision"], source_split=source["split"], source_row_index=i, source_config=source["config"], instruction=INSTRUCTIONS[name], train_source_row_indices=matches[0], **flags)
            if "id" in row:
                metadata["original_id"] = str(row["id"])
            record = dict(id=record_id, benchmark=name, subject=subject, question=question, options=options, answer_index=answer, metadata=metadata)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            answers[answer] += 1
            subjects[subject] += 1
            noptions[len(options)] += 1
            overlaps.update({k: int(v) for k, v in flags.items()})
    tmp.replace(dest)
    manifest = dict(schema_version=1, benchmark=name, records_file=dest.name, n_records=len(rows), sha256=sha256(dest), source=source, answer_counts=dict(sorted(answers.items())), subject_counts=dict(sorted(subjects.items())), option_count_counts=dict(sorted(noptions.items())), maximum_options=max(noptions), protocol=dict(zero_shot=True, chain_of_thought=False, option_order="source_original", question_truncation=False, option_truncation=False, instruction=INSTRUCTIONS[name], normalization="Normalization used ONLY for overlap auditing; model text preserves source strings."), audit=dict(valid_mcq_count=len(rows), duplicate_content_extra_count=len(duplicate_ids), duplicate_content_extra_ids=duplicate_ids, normalized_duplicate_option_count=len(repeated_options), normalized_duplicate_option_ids=repeated_options, official_rows_removed=0, train_overlap_counts=dict(overlaps), clean_question_count=len(rows)-overlaps["overlap_with_auxiliary_train_10k"], train_records_path=str(train_path.relative_to(ROOT)), train_records_sha256=sha256(train_path), train_selection_sha256=sha256(train_path.with_name("selection.json")), normalization="NFKC, casefold, collapse whitespace; conservative primary flag matches question alone, secondary flags match question plus ordered/unordered normalized options", limitations="This audits this experiment's 10000 MMLU auxiliary training rows only; it does not establish absence from upstream Decider/base pretraining or original SFT."))
    write_json(out / f"{name}.manifest.json", manifest)
    print(json.dumps({"benchmark": name, "n_records": len(rows), "maximum_options": max(noptions), "train_overlap": dict(overlaps), "ready": str(dest)}), flush=True)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmarks", nargs="+", choices=list(SPECS), default=list(SPECS))
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed/decider_general_benchmarks_v1")
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw/DeciderBenchmarks_v1")
    ap.add_argument("--training-mmlu", type=Path, default=ROOT / "data/processed/mmlu_auxiliary_10k_v1/records.jsonl")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "COMPLETE").exists():
        raise SystemExit("Output already COMPLETE; refusing to rewrite frozen evaluation data")
    indexes = training_index(args.training_mmlu)
    # MMLU is emitted first so evaluation can start while other downloads complete.
    selected = list(dict.fromkeys(args.benchmarks))
    if "mmlu" in selected:
        prepare("mmlu", args.raw, args.out, args.training_mmlu, indexes)
        selected.remove("mmlu")
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda name: prepare(name, args.raw, args.out, args.training_mmlu, indexes), selected))
    manifests = [json.loads((args.out / f"{name}.manifest.json").read_text()) for name in args.benchmarks]
    manifest = dict(schema_version=1, created_at=datetime.now(timezone.utc).isoformat(), script_sha256=sha256(Path(__file__)), n_records=sum(m["n_records"] for m in manifests), benchmarks={m["benchmark"]: {"records_file": m["records_file"], "n_records": m["n_records"], "sha256": m["sha256"], "manifest_file": m["benchmark"] + ".manifest.json", "manifest_sha256": sha256(args.out / (m["benchmark"] + ".manifest.json"))} for m in manifests}, training_data_modified=False, upstream_adapter_file="vendor/decider/decider/data/core.py", upstream_adapter_sha256=sha256(ROOT / "vendor/decider/decider/data/core.py"), protocol_note="Full official test/validation splits; unlike upstream defaults, no 1500-example sampling cap and no 2000-character MMLU truncation. Paired base and trained evaluation must use identical files and native fixed-option scoring.")
    write_json(args.out / "manifest.json", manifest)
    write_json(args.out / "COMPLETE", {"manifest_sha256": sha256(args.out / "manifest.json"), "n_records": manifest["n_records"]})


if __name__ == "__main__":
    main()
